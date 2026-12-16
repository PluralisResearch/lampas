"""What `reproduce` resolves and checks before anything rents, for a preregistration (`prereg_asked`) and for a
published record's name (`name_asked`), as `up_inputs` does for `up`. It sits outside the package's `__init__`, since
the lane runner loads that module with `nsight` and its selection counts each import there, a type-only one included,
as one every lane loads.
"""

import argparse
import dataclasses
from collections.abc import Sequence
from pathlib import Path

from pluralis.cli import accounts, models, prereg, published, up_inputs
from pluralis.cli.accounts import Setup
from pluralis.cli.provision import commit_of
from pluralis.cli.reproduce import BACKSTOP_HOURS, Asked, refusal, shape_for


def prereg_asked(
    args: argparse.Namespace, words: Sequence[str], seed_options: Sequence[str]
) -> tuple[Asked, Setup] | str:
    """The preregistration's run as asked, with the setup it runs under, or the line that refuses it: the
    preregistration read and checked (`prereg.read_prereg`), then `--commit` and the seed options after `--`, then the
    setup checked as an operator's, so it is refused without an owner set, with the login of each cloud the
    preregistration's seed options or those after `--` rent on (`up_inputs.clouds_named`), then the model's ring shape
    (`reproduce.shape_for`), this command's own commit, which its boxes run (`provision.commit_of`), and what the setup
    and the commit refuse (`reproduce.refusal`). `prereg.PreregError`, `accounts.SetupError` and `PreconditionError`
    for what each refuses."""
    read = prereg.read_prereg(Path(args.target))
    options = [*read.prereg.seed_options, *seed_options]
    taken = up_inputs.taken_options(seed_options, up_inputs.SET_BY_REPRODUCE, passed=frozenset())
    refusals = (
        "refused: --commit beside a preregistration; leave it out, since its boxes run this command's own commit"
        if args.commit is not None
        else None,
        f"refused: {', '.join(taken)} after -- is set by reproduce or the preregistration; give it in the "
        "preregistration, or leave it out"
        if taken
        else None,
        up_inputs.candidates_refusal(args.candidates, read.prereg.stages),
    )
    if (refused := next((line for line in refusals if line is not None), None)) is not None:
        return refused
    setup = accounts.check(words, operator=True, clouds=up_inputs.clouds_named(options))
    store = args.store or models.engine().public_store
    asked = Asked(
        read=read,
        shape=shape_for(read, store),
        hours=args.hours or BACKSTOP_HOURS,
        store=store,
        commit=commit_of(None),
        parts=tuple(args.part),
        candidates=args.candidates,
        seed_options=tuple(seed_options),
    )
    return refusal(asked, setup) or (asked, setup)


def name_asked(
    args: argparse.Namespace, words: Sequence[str], seed_options: Sequence[str]
) -> tuple[Asked, Setup] | str:
    """A published record's rerun as asked, with the setup it runs under, or the line that refuses it, the default
    model's record (`models.DEFAULT`) when no name is given: a name no record is published under, `--commit` or
    `--hours` beside it, and the seed options, then the record fetched and checked (`published.asked_of`), then the
    setup checked as a user's, on vast alone, an operator's when the store or a seed option is given, with the login of
    each cloud the seed options rent on, and what the setup refuses (`reproduce.refusal`), whatever commit the record
    ran, since the release that pins it vouches for it.
    `published.FetchError`, `accounts.SetupError` and `PreconditionError` for what each refuses."""
    taken = up_inputs.taken_options(seed_options, up_inputs.SET_BY_REPRODUCE, passed=frozenset())
    given = {
        "--commit": "its boxes run this command's own commit",
        "--hours": "its guards are armed for twice its wall time",
    }
    beside = [(option, why) for option, why in given.items() if getattr(args, option[2:]) is not None]
    name = args.target or models.DEFAULT
    refusals = (
        published.name_refusal(name),
        *(f"refused: {option} beside a published record; leave it out, since {why}" for option, why in beside),
        f"refused: {', '.join(taken)} after -- is set by reproduce or the record; leave it out" if taken else None,
    )
    if (refused := next((line for line in refusals if line is not None), None)) is not None:
        return refused
    store = args.store or models.engine().public_store
    asked = published.asked_of(name, store=store, parts=args.part, seed_options=seed_options)
    operator = bool(seed_options) or args.store is not None
    setup = accounts.check(words, operator=operator, clouds=up_inputs.clouds_named(seed_options))
    if (why := refusal(asked, setup)) is not None:
        return why
    refused = up_inputs.candidates_refusal(args.candidates, asked.shape.stages)
    return refused or (dataclasses.replace(asked, candidates=args.candidates), setup)
