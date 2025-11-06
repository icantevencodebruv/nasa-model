from __future__ import annotations

import click
import cli.main as cli_main
from typer.main import get_command


def _walk_commands(command: click.Command):
    yield command
    if isinstance(command, click.Group):
        for sub in command.commands.values():
            yield from _walk_commands(sub)


def test_non_boolean_options_do_not_use_dual_flags() -> None:
    click_app = get_command(cli_main.app)
    offenders: list[tuple[str, str, tuple[str, ...], tuple[str, ...]]] = []
    for command in _walk_commands(click_app):
        cmd_name = command.name or "<root>"
        for param in command.params:
            if not isinstance(param, click.Option):
                continue
            if not param.secondary_opts:
                continue
            if isinstance(param.type, click.types.BoolParamType):
                continue
            offenders.append(
                (
                    cmd_name,
                    param.name,
                    tuple(param.opts),
                    tuple(param.secondary_opts),
                )
            )
    assert not offenders, f"Non-boolean options using dual flags: {offenders}"
