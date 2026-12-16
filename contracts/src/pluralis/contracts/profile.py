"""The execution profile holds the values every stage of a ring reads the same way, carried inside the epoch
manifest.

Each field is a knob with its home here, its range or pattern in the type, its default source and its decision in
`contracts/knobs.toml`; the contracts lane checks that the registry and these types agree and that the decoder refuses
a value outside each range. The sampling defaults are the model card's recommendation in thousandths, since a signed
document holds no floats. DeepSeek V4's card gives temperature 1.0 and top-p 1.0, and top-p 0.95 for agentic turns.
A request may ask for any temperature from 0 to 2.0 on any ring, 0 being greedy decoding, but a ring's default is
greedy only on a test ring, for the identity check of speculative decoding against plain decoding, since a ring's rate
is claimed at its model card's temperature. So a profile holds a temperature of 0 only with `test_ring_greedy`, the
flag that marks a greedy test ring, and the flag only with a temperature of 0 (`check_greedy_test_ring`); a stage
accepts such a manifest only when it was started as a test ring's. The engine build names the build every stage of the
ring runs. Two flags, `code_prefill_frames` and `code_decode_frames`, make a frame of that operation carry its hidden
rows coded by the activation codec, lossy by design, so both are false except in the compression arm's epochs.

There is no prefill share cap. Under strict decode-first scheduling it changes nothing, so decode keeps its priority
through the high-priority stream, a higher GPU priority for decode work and ageing that reorders only the prefill
queue. The ageing bound is no field either, because it is live scheduling policy and not a value fixed for an epoch.
The engine build also fixes each stage's weights, since it names the checkpoint files its plugins pin by SHA-256.

No field chooses the kernels. A stage's layers run batched kernels over all of a frame's rows, as production engines
do: each reads a weight once a frame and may round a row by the frame's row count, and each serves once its error
against an fp64 oracle passes the kernel check at every width a stage serves. So a verify frame's rows are held to
its positions' rows in frames of one within the kernel gate, never by their bits, and a manifest that names
`batch_variant_kernels` is refused as an unknown field.
"""

from enum import StrEnum
from typing import Annotated, Final

import msgspec

from pluralis.contracts.errors import ContractError, ErrorCode
from pluralis.contracts.limits import MAX_DRAFT_LENGTH, MAX_POSITIONS_PER_ROW
from pluralis.contracts.scalars import Contract

# units: thousandths. why: 2.0 is the most any serving API takes
MAX_TEMPERATURE_MILLI: Final = 2000
# units: thousandths. why: 0 is greedy decoding, which a request may ask for and a ring's default holds only on a
# greedy test ring
TemperatureMilli = Annotated[int, msgspec.Meta(ge=0, le=MAX_TEMPERATURE_MILLI)]
# units: thousandths. why: top-p 0 keeps no token, and 1.0 keeps the whole distribution
TopPMilli = Annotated[int, msgspec.Meta(ge=1, le=1000)]


class DraftingRule(StrEnum):
    """The drafter proposes each draft by sampling it from its own distribution (the default), or by taking its
    argmax.

    The verifier keeps a draft with probability min(1, p/q) under either rule, with q the law the draft was drawn from;
    an argmax draft is a point mass, so its acceptance probability is p(x). Point mass stays as a comparison arm.
    """

    SAMPLED = "sampled"
    POINT_MASS = "point_mass"


class SamplingDefaults(Contract, frozen=True, kw_only=True):
    """The model card's sampling recommendation, applied when a request sets none, in thousandths; on a greedy test
    ring, temperature 0."""

    # why: 0, greedy decoding, is a greedy test ring's default alone, which `check_greedy_test_ring` holds against the
    # flag
    temperature_milli: TemperatureMilli
    top_p_milli: TopPMilli
    agentic_top_p_milli: TopPMilli


class ExecutionProfile(Contract, frozen=True, kw_only=True):
    """The ring-wide execution values: sampling defaults, the drafting rule, the draft length K, the prefill chunk,
    the engine build every stage runs, whether the ring is a greedy test ring, and whether prefill and decode frames
    carry hidden rows coded by the activation codec. A change takes effect with the next epoch."""

    sampling: SamplingDefaults
    drafting_rule: DraftingRule
    draft_length: Annotated[int, msgspec.Meta(ge=0, le=MAX_DRAFT_LENGTH)]
    prefill_chunk_positions: Annotated[int, msgspec.Meta(ge=1, le=MAX_POSITIONS_PER_ROW)]
    # why: each epoch pins one engine build, since a stage of another build computes other hidden rows,
    # and the build names the checkpoint files its plugins pin, so it pins every stage's weights as well
    engine_build: Annotated[
        str,
        msgspec.Meta(
            pattern=r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,127}(?!\n)$",
            description="the engine build every stage of the ring runs, such as a version and a commit, which "
            "names the engine's code, torch's build and the checkpoint files its plugins pin: 1 to 128 ASCII letters, "
            "digits, dots, underscores, plus signs or hyphens, a letter or a digit first",
        ),
    ]
    # why: a greedy default is a test setting only, so every ring but a greedy test ring states false
    test_ring_greedy: Annotated[
        bool,
        msgspec.Meta(
            description="true only in a greedy test ring's manifest, whose temperature_milli is then 0, so a request "
            "that names no temperature decodes greedily; false on every other ring, whose temperature_milli is above "
            "0",
        ),
    ]
    # why: coded rows are lossy by design, so every ring states each flag, and only the compression arm's sets one
    code_prefill_frames: Annotated[
        bool,
        msgspec.Meta(
            description="whether a prefill frame's hidden rows travel coded by the activation codec, false by default",
        ),
    ]
    code_decode_frames: Annotated[
        bool,
        msgspec.Meta(
            description="whether a decode frame's hidden rows travel coded by the activation codec, false by default",
        ),
    ]


def check_greedy_test_ring(profile: ExecutionProfile) -> None:
    """Refuse as `manifest_invalid` a temperature of 0 without `test_ring_greedy`, and the flag with a temperature
    above 0, naming the field at fault: a greedy default is a greedy test ring's alone, and the flag means greedy
    decoding."""
    temperature = profile.sampling.temperature_milli
    if temperature == 0 and not profile.test_ring_greedy:
        detail = "profile.sampling.temperature_milli: 0 is greedy decoding, held only with profile.test_ring_greedy"
        raise ContractError(ErrorCode.MANIFEST_INVALID, detail)
    if profile.test_ring_greedy and temperature != 0:
        detail = f"profile.test_ring_greedy: a greedy test ring's temperature_milli is 0, not {temperature}"
        raise ContractError(ErrorCode.MANIFEST_INVALID, detail)
