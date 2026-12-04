"""Synthetic native command seam; no installed plugin discovery or provider calls."""
import argparse
import json
from types import SimpleNamespace

import pytest

from adapters.hermes import reel_cli


def test_registered_weekly_entry_refuses_even_empty_history(weekly, monkeypatch, capsys):
    import sqlite3
    from scripts.weekly_rehearsal import JOB

    args, harness, _calls = weekly
    with sqlite3.connect(args['home'] / 'state.db') as conn:
        conn.execute('DELETE FROM messages')
        conn.execute('DELETE FROM sessions')
    # A genuine parser + handler path, not a controller invocation callback.
    reel_cli.bind(SimpleNamespace(llm=object(), dispatch_tool=harness.dispatch_tool))
    parser = argparse.ArgumentParser()
    reel_cli.register_cli(parser)
    parsed = parser.parse_args([
        'weekly', '--root', str(args['root']), '--cast-config', str(args['cast']),
        '--assets-dir', str(args['assets']), '--home', str(args['home']),
        '--occurrence', '2026-11-27T23:00:00Z',
        '--since', '2026-11-20', '--until', '2026-11-27',
        '--source', 'openai', '--model', 'synthetic-image',
        '--writer-provider', 'synthetic', '--writer-model', 'synthetic-writer',
    ])
    try:
        assert parsed.func(parsed) == 2
        result = json.loads(capsys.readouterr().out)
        assert result == {'job': JOB, 'phase': 'refused', 'reason': 'strict_writer_route_unavailable'}
        assert harness.llm_calls == harness.image_calls == []
        assert not args['root'].exists()
    finally:
        reel_cli.bind(None)


def _entry_args(args):
    parser = argparse.ArgumentParser()
    reel_cli.register_cli(parser)
    argv = ['weekly']
    for key, flag in [('root', 'root'), ('cast', 'cast-config'), ('assets', 'assets-dir'),
                      ('home', 'home'), ('occurrence', 'occurrence'), ('since', 'since'),
                      ('until', 'until'), ('source', 'source'), ('model', 'model'),
                      ('writer_provider', 'writer-provider'), ('writer_model', 'writer-model')]:
        argv += ['--' + flag, str(args[key])]
    if args.get('writer_reasoning_effort') is not None:
        argv += ['--writer-reasoning-effort', str(args['writer_reasoning_effort'])]
    return parser.parse_args(argv)


def _inert_entry(args, ctx):
    """Not a host capability: explicitly inject the offline single-route seam."""
    from adapters.hermes.weekly_cli import InertStrictWriter, weekly_command
    return weekly_command(args, ctx=ctx, _inert_writer=InertStrictWriter(
        getattr(ctx.llm, 'complete', lambda **kw: None), args.writer_provider, args.writer_model))


def test_native_entry_full_real_handlers_and_writer_adapter(weekly, monkeypatch, capsys):
    from canon import providers
    args, harness, _calls = weekly
    routes = []

    def complete(**kwargs):
        routes.append((kwargs['provider'], kwargs['model']))
        text = kwargs['messages'][1]['content']
        prompt, tail = text.split('\n\nInput JSON:\n', 1)
        payload, _, hint = tail.partition('\n\nResponse shape:\n')
        answer = harness.llm_complete_json(prompt=prompt, payload=json.loads(payload),
                                           schema_hint=json.loads(hint) if hint else None)
        return SimpleNamespace(text=json.dumps(answer), usage=None)

    original = providers.make_generator
    def generate(source, **kwargs):
        return original(source, **kwargs, transport=harness.transport, env={'OPENAI_API_KEY': 'synthetic'})
    monkeypatch.setattr(providers, 'make_generator', generate)
    reel_cli.bind(SimpleNamespace(llm=SimpleNamespace(complete=complete), dispatch_tool=harness.dispatch_tool))
    try:
        parsed = _entry_args(args)
        assert _inert_entry(parsed, reel_cli._CTX) == 0
        assert json.loads(capsys.readouterr().out)['phase'] == 'complete'
        assert 0 < len(harness.image_calls) <= 6
        assert routes and set(routes) == {('synthetic', 'synthetic-writer')}
        before = len(routes), len(harness.image_calls), len(harness.vision_calls)
        assert _inert_entry(parsed, reel_cli._CTX) == 0
        assert json.loads(capsys.readouterr().out)['phase'] == 'complete'
        assert before == (len(routes), len(harness.image_calls), len(harness.vision_calls))
    finally:
        reel_cli.bind(None)


@pytest.mark.parametrize('case,code,phase', [('busy', 3, 'busy'), ('home', 2, 'refused'),
                                          ('interruption', 2, 'refused')])
def test_entry_exit_and_diagnostic_redaction(weekly, monkeypatch, capsys, case, code, phase):
    args, harness, _calls = weekly
    if case == 'busy':
        (args['root'] / 'weekly-reel/2026-W48/claim').mkdir(parents=True)
    elif case == 'home':
        monkeypatch.setenv('HERMES_HOME', str(args['home'] / 'wrong'))
    else:
        def fail(*_args, **_kwargs):
            print('PRIVATE PROMPT DATA')
            raise RuntimeError('PRIVATE PROVIDER RESPONSE')
        monkeypatch.setattr(reel_cli, 'reel_command', fail)
    rc = _inert_entry(_entry_args(args), SimpleNamespace(llm=object(), dispatch_tool=harness.dispatch_tool))
    assert rc == code
    output = capsys.readouterr()
    assert json.loads(output.out)['phase'] == phase
    assert 'PRIVATE' not in output.out + output.err
    assert harness.image_calls == []


@pytest.mark.parametrize('changes', [dict(since='2026-11-21'), dict(until='2026-11-28'),
                                     dict(occurrence='2026-11-27T23:00:00'), dict(model=''),
                                     dict(source='host'), dict(since='20261120')])
def test_invalid_window_or_binding_never_invokes(weekly, changes):
    from scripts.weekly_rehearsal import run_weekly
    args, harness, calls = weekly
    with pytest.raises(ValueError):
        run_weekly(**dict(args, **changes))
    assert calls == []


# Share the synthetic fixture without broadening history or loading host tools.
@pytest.mark.parametrize('change', ['asset', 'model', 'writer_model', 'occurrence'])
def test_pending_receipt_binds_material_inputs(weekly, change):
    from scripts.weekly_rehearsal import run_weekly
    args, harness, calls = weekly
    (args['assets'] / 'approvals.json').unlink()
    assert run_weekly(**args)['phase'] == 'approval_refused'
    if change == 'asset':
        path = args['assets'] / 'kits/weekly-lead/kit.json'
        path.write_bytes(path.read_bytes() + b' ')
    elif change == 'occurrence':
        args[change] = '2026-11-27T22:00:00+00:00'
    else:
        args[change] += '-changed'
    with pytest.raises(ValueError, match='run inputs changed'):
        run_weekly(**args)
    assert len(calls) == 1
    assert harness.image_calls == []


@pytest.mark.parametrize('collision', ['home', 'assets', 'foreign-root'])
def test_weekly_state_cannot_overlap_other_state(weekly, collision):
    from scripts.weekly_rehearsal import run_weekly
    args, harness, calls = weekly
    if collision == 'foreign-root':
        args['root'].mkdir()
        (args['root'] / 'daily').mkdir()
    else:
        args['root'] = args[collision] / 'weekly'
    with pytest.raises(ValueError, match='weekly-only'):
        run_weekly(**args)
    assert calls == []


@pytest.mark.parametrize('surface', ['complete', 'complete_strict'])
def test_unverified_host_refuses_before_private_work(weekly, monkeypatch, capsys, surface):
    from scripts import weekly_rehearsal
    from adapters.hermes.weekly_cli import weekly_command
    args, harness, _calls = weekly
    entered = []
    def private_work(**kwargs):
        entered.append('private-work')
        return {'phase': 'no_story'}
    def failing_primary(**kwargs):
        entered.append('primary')
        raise TimeoutError('synthetic primary failure')
    monkeypatch.setattr(weekly_rehearsal, 'run_weekly', private_work)
    llm = SimpleNamespace(**{surface: failing_primary})
    rc = weekly_command(_entry_args(args), ctx=SimpleNamespace(llm=llm, dispatch_tool=harness.dispatch_tool))
    assert entered == []  # No private history/planning, primary or fallback route.
    assert not args['root'].exists()
    assert rc == 2
    assert json.loads(capsys.readouterr().out)['reason'] == 'strict_writer_route_unavailable'


@pytest.mark.parametrize('field', ['writer_provider', 'writer_model', 'model'])
@pytest.mark.parametrize('sentinel', ['auto', 'AUTO', 'default', 'inherit', 'inherited', 'main', 'none', ' '])
def test_route_sentinels_refuse_without_private_work(weekly, field, sentinel):
    from scripts.weekly_rehearsal import run_weekly
    args, harness, calls = weekly
    with pytest.raises(ValueError, match='explicit supported'):
        run_weekly(**dict(args, **{field: sentinel}))
    assert calls == []
    assert not args['root'].exists()


def test_inert_strict_primary_failure_does_not_route_again(weekly, capsys):
    from adapters.hermes.weekly_cli import InertStrictWriter, weekly_command
    args, harness, _calls = weekly
    routes = []
    def primary(**kwargs):
        routes.append(('primary', kwargs['provider'], kwargs['model']))
        raise TimeoutError('PRIVATE synthetic primary timeout')
    def fallback(**kwargs):
        routes.append(('forbidden-fallback',))
        raise AssertionError('must not route through ctx.llm')
    ctx = SimpleNamespace(llm=SimpleNamespace(complete=fallback), dispatch_tool=harness.dispatch_tool)
    rc = weekly_command(_entry_args(args), ctx=ctx, _inert_writer=InertStrictWriter(
        primary, args['writer_provider'], args['writer_model']))
    assert routes == [('primary', 'synthetic', 'synthetic-writer')]
    assert rc == 2
    assert 'PRIVATE' not in capsys.readouterr().out
    assert harness.image_calls == []


def _make_strict_host_llm(harness, recorded_calls, *, error: BaseException | None = None):
    def complete(
        messages,
        *,
        provider=None,
        model=None,
        temperature=None,
        max_tokens=None,
        timeout=None,
        agent_id=None,
        profile=None,
        purpose=None,
        task=None,
        strict_route=False,
        reasoning_effort=None,
    ):
        call_record = {
            'provider': provider,
            'model': model,
            'strict_route': strict_route,
            'reasoning_effort': reasoning_effort,
            'timeout': timeout,
            'task': task,
            'profile': profile,
        }
        recorded_calls.append(call_record)
        if error is not None:
            raise error
        text = messages[1]['content']
        prompt, tail = text.split('\n\nInput JSON:\n', 1)
        payload, _, hint = tail.partition('\n\nResponse shape:\n')
        answer = harness.llm_complete_json(
            prompt=prompt,
            payload=json.loads(payload),
            schema_hint=json.loads(hint) if hint else None,
        )
        return SimpleNamespace(text=json.dumps(answer), usage=None)

    return SimpleNamespace(complete=complete)


@pytest.mark.parametrize(
    'llm_factory,extra_args',
    [
        (lambda: SimpleNamespace(complete=lambda **kw: None), {}),
        (
            lambda: SimpleNamespace(
                complete=lambda messages, *, provider=None, model=None, max_tokens=None, timeout=None: None
            ),
            {'writer_provider': 'deepseek', 'writer_model': 'deepseek-chat'},
        ),
        (
            lambda: SimpleNamespace(
                complete=lambda messages, *, provider=None, model=None, strict_route=True: None
            ),
            {'writer_provider': 'deepseek', 'writer_model': 'deepseek-chat'},
        ),
        (
            lambda: SimpleNamespace(
                complete=lambda messages, *, provider=None, model=None, strict_route=False: None
            ),
            {
                'writer_provider': 'openai-codex',
                'writer_model': 'gpt-6.2-astra',
                'writer_reasoning_effort': 'high',
            },
        ),
    ],
)
def test_non_strict_or_partial_host_llm_refuses_before_private_work(
    weekly, capsys, llm_factory, extra_args
):
    from adapters.hermes.weekly_cli import weekly_command

    args, harness, _calls = weekly
    bound_args = dict(args, **extra_args)
    rc = weekly_command(
        _entry_args(bound_args),
        ctx=SimpleNamespace(llm=llm_factory(), dispatch_tool=harness.dispatch_tool),
    )
    assert rc == 2
    assert json.loads(capsys.readouterr().out)['reason'] == 'strict_writer_route_unavailable'
    assert harness.llm_calls == harness.image_calls == []
    assert not bound_args['root'].exists()


@pytest.mark.parametrize(
    'provider,model,effort',
    [
        ('deepseek', 'deepseek-chat', None),
        ('openai-codex', 'gpt-6.2-astra', 'high'),
    ],
)
def test_strict_host_writer_admits_qualified_routes_end_to_end(
    weekly, monkeypatch, capsys, provider, model, effort
):
    from canon import providers

    args, harness, _calls = weekly
    recorded = []
    strict_llm = _make_strict_host_llm(harness, recorded)
    original = providers.make_generator

    def generate(source, **kwargs):
        return original(source, **kwargs, transport=harness.transport, env={'OPENAI_API_KEY': 'synthetic'})

    monkeypatch.setattr(providers, 'make_generator', generate)
    reel_cli.bind(SimpleNamespace(llm=strict_llm, dispatch_tool=harness.dispatch_tool))
    try:
        parser = argparse.ArgumentParser()
        reel_cli.register_cli(parser)
        bound = dict(
            args,
            writer_provider=provider,
            writer_model=model,
            writer_reasoning_effort=effort,
        )
        parsed = _entry_args(bound)
        assert parsed.func(parsed) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload['phase'] == 'complete'
        assert 0 < len(harness.image_calls) <= 6
        assert recorded
        assert all(
            c['strict_route'] is True
            and c['provider'] == provider
            and c['model'] == model
            and c['reasoning_effort'] == effort
            and c['task'] is None
            and c['profile'] is None
            and c['timeout'] == (30.0 if provider == 'openai-codex' else 120.0)
            for c in recorded
        )
        before = len(recorded), len(harness.image_calls), len(harness.vision_calls)
        assert parsed.func(parsed) == 0
        assert json.loads(capsys.readouterr().out)['phase'] == 'complete'
        assert (len(recorded), len(harness.image_calls), len(harness.vision_calls)) == before
    finally:
        reel_cli.bind(None)


@pytest.mark.parametrize(
    'provider,model,effort',
    [
        ('openai-codex', 'gpt-6.2-astra', None),
        ('openai-codex', 'gpt-5.5', 'high'),
        ('openai-codex', 'gpt-6.2-astra', 'medium'),
        ('deepseek', 'deepseek-chat', 'high'),
        ('deepseek', 'latest', None),
        ('openrouter', 'deepseek/deepseek-chat', None),
    ],
)
def test_unqualified_strict_route_refused_before_private_work(
    weekly, capsys, provider, model, effort
):
    from adapters.hermes.weekly_cli import weekly_command

    args, harness, _calls = weekly
    recorded = []
    strict_llm = _make_strict_host_llm(harness, recorded)
    bound = dict(
        args,
        writer_provider=provider,
        writer_model=model,
        writer_reasoning_effort=effort,
    )
    rc = weekly_command(
        _entry_args(bound),
        ctx=SimpleNamespace(llm=strict_llm, dispatch_tool=harness.dispatch_tool),
    )
    assert rc == 2
    assert json.loads(capsys.readouterr().out)['reason'] == 'strict_writer_route_unavailable'
    assert recorded == []
    assert harness.llm_calls == harness.image_calls == []
    assert not bound['root'].exists()


def test_strict_host_primary_failure_latches_without_retry(weekly, capsys):
    args, harness, _calls = weekly
    recorded = []
    strict_llm = _make_strict_host_llm(harness, recorded, error=TimeoutError('PRIVATE host timeout'))
    reel_cli.bind(SimpleNamespace(llm=strict_llm, dispatch_tool=harness.dispatch_tool))
    try:
        bound = dict(
            args,
            writer_provider='openai-codex',
            writer_model='gpt-6.2-astra',
            writer_reasoning_effort='high',
        )
        parsed = _entry_args(bound)
        rc = parsed.func(parsed)
        assert rc == 2
        output = capsys.readouterr()
        assert json.loads(output.out)['phase'] == 'refused'
        assert 'PRIVATE' not in output.out + output.err
        assert len(recorded) == 1
        assert harness.image_calls == []
    finally:
        reel_cli.bind(None)


def _weekly_plugin_cfg(args, **overrides):
    cfg = {
        'job_id': 'weekly-synthetic-job',
        'root': str(args['root']),
        'cast_config': str(args['cast']),
        'assets_dir': str(args['assets']),
        'home': str(args['home']),
        'source': args['source'],
        'model': args['model'],
        'writer_provider': 'openai-codex',
        'writer_model': 'gpt-6.2-astra',
        'writer_reasoning_effort': 'high',
        'profile': 'default',
    }
    cfg.update(overrides)
    return cfg


@pytest.mark.parametrize(
    'case,expected_reason',
    [
        ('unexpected_args', 'unexpected_tool_arguments'),
        ('outside_cron', 'untrusted_cron_execution'),
        ('direct_manual', 'untrusted_cron_execution'),
        ('missing_instant', 'untrusted_cron_execution'),
        ('missing_config', 'weekly_config_unconfigured'),
        ('job_mismatch', 'cron_job_mismatch'),
        ('profile_mismatch', 'cron_profile_mismatch'),
    ],
)
def test_weekly_tool_refuses_untrusted_execution_or_config(weekly, case, expected_reason):
    from adapters.hermes.weekly_cli import weekly_tool_handler

    args, harness, _calls = weekly
    recorded = []
    strict_llm = _make_strict_host_llm(harness, recorded)
    exec_obj = SimpleNamespace(
        job_id='weekly-synthetic-job',
        job_name='Synthetic Weekly',
        execution_id='exec-1',
        source='builtin',
        scheduled_instant='2026-11-27T18:00:00-05:00',
        started_at='2026-11-27T23:00:05+00:00',
        profile='default',
    )
    cfg = _weekly_plugin_cfg(args)
    tool_args = {}
    if case == 'unexpected_args':
        tool_args = {'occurrence': '2026-11-27T23:00:00Z'}
    elif case == 'outside_cron':
        exec_obj = None
    elif case == 'direct_manual':
        exec_obj.source = 'direct'
        exec_obj.scheduled_instant = None
    elif case == 'missing_instant':
        exec_obj.scheduled_instant = None
    elif case == 'missing_config':
        cfg = None
    elif case == 'job_mismatch':
        exec_obj.job_id = 'other-job'
    elif case == 'profile_mismatch':
        exec_obj.profile = 'other-profile'

    ctx = SimpleNamespace(
        llm=strict_llm,
        dispatch_tool=harness.dispatch_tool,
        current_cron_execution=lambda: exec_obj,
        get_config=lambda key, default=None: cfg if key == 'weekly' else default,
    )
    payload = json.loads(weekly_tool_handler(tool_args, ctx=ctx))
    assert payload == {'job': 'weekly-reel', 'phase': 'refused', 'reason': expected_reason}
    assert recorded == []
    assert harness.llm_calls == harness.image_calls == []
    assert not args['root'].exists()


def test_weekly_tool_executes_from_trusted_cron_execution_end_to_end(weekly, monkeypatch):
    from canon import providers
    from adapters.hermes.weekly_cli import weekly_tool_handler

    args, harness, _calls = weekly
    recorded = []
    strict_llm = _make_strict_host_llm(harness, recorded)
    original = providers.make_generator

    def generate(source, **kwargs):
        return original(source, **kwargs, transport=harness.transport, env={'OPENAI_API_KEY': 'synthetic'})

    monkeypatch.setattr(providers, 'make_generator', generate)
    exec_obj = SimpleNamespace(
        job_id='weekly-synthetic-job',
        job_name='Synthetic Weekly',
        execution_id='exec-1',
        source='builtin',
        scheduled_instant='2026-11-27T18:00:00-05:00',
        started_at='2026-11-27T23:00:05+00:00',
        profile='default',
    )
    cfg = _weekly_plugin_cfg(args)
    ctx = SimpleNamespace(
        llm=strict_llm,
        dispatch_tool=harness.dispatch_tool,
        current_cron_execution=lambda: exec_obj,
        get_config=lambda key, default=None: cfg if key == 'weekly' else default,
    )
    payload = json.loads(weekly_tool_handler({}, ctx=ctx))
    assert payload == {'job': 'weekly-reel', 'phase': 'complete', 'run_key': '2026-W48'}
    assert 0 < len(harness.image_calls) <= 6
    assert recorded and all(
        c['provider'] == 'openai-codex'
        and c['model'] == 'gpt-6.2-astra'
        and c['reasoning_effort'] == 'high'
        and c['strict_route'] is True
        and c['timeout'] == 30.0
        for c in recorded
    )
    status = json.loads((args['root'] / 'weekly-reel/2026-W48/status.json').read_text(encoding='utf-8'))
    assert status['binding']['since'] == '2026-11-20'
    assert status['binding']['until'] == '2026-11-27'
    assert status['binding']['occurrence'] == '2026-11-27T23:00:00+00:00'
    assert status['binding']['writer_reasoning_effort'] == 'high'

    before = len(recorded), len(harness.image_calls), len(harness.vision_calls)
    replay = json.loads(weekly_tool_handler(None, ctx=ctx))
    assert replay == payload
    assert (len(recorded), len(harness.image_calls), len(harness.vision_calls)) == before


def test_weekly_tool_reports_a_flagged_week_as_complete_with_a_count_only(weekly, monkeypatch):
    from canon import providers
    from adapters.hermes.weekly_cli import weekly_tool_handler
    from test_weekly_rehearsal import _flag_every_panel

    args, harness, _calls = weekly
    _flag_every_panel(harness)
    original = providers.make_generator

    def generate(source, **kwargs):
        return original(source, **kwargs, transport=harness.transport, env={'OPENAI_API_KEY': 'synthetic'})

    monkeypatch.setattr(providers, 'make_generator', generate)
    exec_obj = SimpleNamespace(
        job_id='weekly-synthetic-job',
        job_name='Synthetic Weekly',
        execution_id='exec-1',
        source='builtin',
        scheduled_instant='2026-11-27T18:00:00-05:00',
        started_at='2026-11-27T23:00:05+00:00',
        profile='default',
    )
    cfg = _weekly_plugin_cfg(args)
    ctx = SimpleNamespace(
        llm=_make_strict_host_llm(harness, []),
        dispatch_tool=harness.dispatch_tool,
        current_cron_execution=lambda: exec_obj,
        get_config=lambda key, default=None: cfg if key == 'weekly' else default,
    )
    payload = json.loads(weekly_tool_handler({}, ctx=ctx))
    review_flags = payload.pop('review_flags')
    assert payload == {'job': 'weekly-reel', 'phase': 'complete', 'run_key': '2026-W48'}
    assert type(review_flags) is int and review_flags > 0


def test_plugin_register_exposes_cli_and_declared_weekly_tool():
    import importlib.util
    from test_weekly_rehearsal import REPO_ROOT

    spec = importlib.util.spec_from_file_location('reel_plugin_entry', REPO_ROOT / '__init__.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cli_calls = []
    tool_calls = []
    fake_ctx = SimpleNamespace(
        register_cli_command=lambda **kw: cli_calls.append(kw),
        register_tool=lambda **kw: tool_calls.append(kw),
    )
    try:
        module.register(fake_ctx)
        assert [c['name'] for c in cli_calls] == ['reel']
        assert [t['name'] for t in tool_calls] == ['reel_run_weekly']
        schema = tool_calls[0]['schema']
        assert schema['parameters']['properties'] == {}
        assert schema['parameters']['additionalProperties'] is False
    finally:
        reel_cli.bind(None)


def test_weekly_tool_handler_works_without_repo_on_sys_path(monkeypatch):
    import sys
    from pathlib import Path
    from test_weekly_rehearsal import REPO_ROOT
    from adapters.hermes.weekly_cli import is_qualified_strict_writer_route, weekly_tool_handler

    repo_resolved = str(REPO_ROOT.resolve())
    filtered_path = [
        entry for entry in sys.path
        if entry and str(Path(entry).resolve()) != repo_resolved
    ]
    monkeypatch.setattr(sys, 'path', filtered_path)
    monkeypatch.delitem(sys.modules, 'scripts.weekly_rehearsal', raising=False)
    monkeypatch.delitem(sys.modules, 'scripts', raising=False)

    fake_ctx = SimpleNamespace(
        current_cron_execution=lambda: None,
        get_config=lambda _k, _d=None: None,
    )
    payload = json.loads(weekly_tool_handler({}, ctx=fake_ctx))
    assert payload == {'job': 'weekly-reel', 'phase': 'refused', 'reason': 'untrusted_cron_execution'}
    assert is_qualified_strict_writer_route('openai-codex', 'gpt-6.2-astra', 'high') is True
    assert str(REPO_ROOT) in sys.path or repo_resolved in sys.path


def test_weekly_command_separates_strict_writer_from_native_vision_llm(weekly, monkeypatch, capsys):
    from canon import providers
    from adapters.hermes.weekly_cli import weekly_command

    args, harness, _calls = weekly
    recorded = []
    vision_calls = []
    strict_base = _make_strict_host_llm(harness, recorded)

    def complete_structured(**kwargs):
        vision_calls.append(kwargs)
        inner = json.loads(
            harness.dispatch_tool(
                'vision_analyze',
                {'image_url': kwargs['input'][0]['url'], 'question': kwargs['instructions']},
            )
        )
        return SimpleNamespace(parsed=json.loads(inner['analysis']), text='')

    def dispatch_multimodal(tool, payload):
        if tool == 'vision_analyze':
            return json.dumps({
                '_multimodal': True,
                'content': [
                    {'type': 'text', 'text': 'Image loaded.'},
                    {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,synthetic'}},
                ],
            })
        return harness.dispatch_tool(tool, payload)

    original = providers.make_generator

    def generate(source, **kwargs):
        return original(source, **kwargs, transport=harness.transport, env={'OPENAI_API_KEY': 'synthetic'})

    monkeypatch.setattr(providers, 'make_generator', generate)
    host_llm = SimpleNamespace(complete=strict_base.complete, complete_structured=complete_structured)
    bound = dict(
        args,
        writer_provider='openai-codex',
        writer_model='gpt-6.2-astra',
        writer_reasoning_effort='high',
    )
    rc = weekly_command(
        _entry_args(bound),
        ctx=SimpleNamespace(llm=host_llm, dispatch_tool=dispatch_multimodal),
    )
    assert rc == 0
    assert json.loads(capsys.readouterr().out)['phase'] == 'complete'
    assert recorded and all(c['strict_route'] is True for c in recorded)
    assert vision_calls and all(c['purpose'] == 'agent-reel-vision' for c in vision_calls)


from test_weekly_rehearsal import weekly  # noqa: E402,F401
