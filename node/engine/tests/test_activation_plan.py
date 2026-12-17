"""Which cuts and steps a stage's activation codec loads and the rings it refuses (ACODEC-4), and the layout a coded
frame must have (ACODEC-5), on the CPU.

The ring is V4 Pro 0813's eleven-stage cut, [0, 5), [5, 11), ..., [53, 59), [59, 61): a stage decodes at the layer
before its first and encodes at its last, so its cuts are written here by hand from those ranges. The state folder
holds empty files under the fit's names, since planning checks only that each file is there.
"""

import dataclasses
import math
from pathlib import Path

import pytest
import torch

from pluralis.cli.ring_cut import RingModel
from pluralis.contracts.frame import Codec, Dtype, FrameHeader, TensorDescriptor, encode_frame
from pluralis.contracts.manifest import EpochManifest
from pluralis.contracts.plan import Operation, Plan, PlanRow
from pluralis.engine.backends.cpu import CpuBackend
from pluralis.engine.frames.activation import EMBEDDING_FILE, CodecPlan, CodecRefusedError, Side, codec_plan, cut_file
from pluralis.engine.frames.activation_cuda import ActivationCodec, CutState
from pluralis.engine.frames.codec import FrameCodec, FrameRefusedError
from pluralis.engine.plugins.deepseek_v4.config import CODECS, PRO_0813_CUTS, PRO_0813_ID, RING_CUTS
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.ports import ActivationCoder, CodecCuts
from pluralis.testing.manifests import MODEL_ID, RingStage, manifest, profile

STAGES = RING_CUTS[PRO_0813_ID][11]
PRO = RingModel(
    model_id=PRO_0813_ID,
    layers=STAGES[-1].stop,
    partition=tuple((f"stage-{index}", layers.start, layers.stop) for index, layers in enumerate(STAGES)),
)
BOTH = frozenset({Operation.PREFILL, Operation.DECODE})


def ring(coded: frozenset[Operation]) -> EpochManifest:
    """Pro's eleven-stage ring whose profile codes the frames of `coded`, at the lane's chunk of 16 and K = 3."""
    stages = [
        RingStage(node_id=node, address=f"memory-{node}:1", layer_start=start, layer_end=end)
        for node, start, end in PRO.partition
    ]
    return manifest(stages, execution=profile(model_id=PRO_0813_ID, coded=coded), model=PRO)


def state_folder(tmp_path: Path, cuts: tuple[int, ...]) -> Path:
    """A folder holding the state files of `cuts` and the embedding table, each empty."""
    for name in (*(cut_file(cut) for cut in cuts), EMBEDDING_FILE):
        (tmp_path / name).touch()
    return tmp_path


@pytest.mark.unit
@pytest.mark.assertion("ACODEC-4")
@pytest.mark.parametrize(
    ("index", "receive", "send", "steps"),
    [
        (0, None, 4, {(Side.ENCODE, Operation.PREFILL): 1.0, (Side.ENCODE, Operation.DECODE): 0.3}),
        (
            1,
            4,
            10,
            {
                (Side.DECODE, Operation.PREFILL): 1.0,
                (Side.DECODE, Operation.DECODE): 0.3,
                (Side.ENCODE, Operation.PREFILL): 1.0,
                (Side.ENCODE, Operation.DECODE): 0.2,
            },
        ),
        (10, 58, None, {(Side.DECODE, Operation.PREFILL): 1.0, (Side.DECODE, Operation.DECODE): 0.1}),
    ],
    ids=["head", "first body", "tail"],
)
def test_each_stage_codes_at_the_layers_its_range_bounds_with_their_steps(tmp_path, index, receive, send, steps):
    """The head encodes at its last layer, a body decodes at the layer before its first and encodes at its last, and
    the tail decodes, each side at its cut's prompt step for prefill and generated step for decode, with prefill's
    graphs sized to the chunk and decode's to K + 1. A cut one layer off decodes against another cut's basis, which
    serves on with every row wrong, and a step taken from the wrong table or cut codes too coarsely or too finely."""
    cuts = CodecCuts(
        prompt_steps=CODECS[PRO_0813_ID].prompt_steps,
        generated_steps=CODECS[PRO_0813_ID].generated_steps,
        state_folder=state_folder(tmp_path, PRO_0813_CUTS),
    )
    plan = codec_plan(cuts, ring(BOTH), index)
    assert plan is not None
    assert (plan.receive, plan.send, plan.steps) == (receive, send, steps)
    assert plan.max_rows == {Operation.PREFILL: 16, Operation.DECODE: 4}


@pytest.mark.unit
@pytest.mark.assertion("ACODEC-4")
@pytest.mark.parametrize(
    ("coded", "prompt_steps"),
    [
        (frozenset({Operation.PREFILL}), [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
        (BOTH, [1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.0, 2.0]),
    ],
    ids=["prefill alone", "prefill and decode"],
)
def test_pros_prompt_rows_take_the_steps_chosen_beside_decode_only_on_a_ring_that_codes_decode(
    tmp_path, coded, prompt_steps
):
    """V4 Pro 0813's own codec table, stage by stage: on a ring that codes prefill frames alone each sender codes
    prompt rows at step 1.0 at its cut, 4 to 58 in order, and on one that codes decode frames too at the steps chosen
    beside the generated rows', 0.5 at cuts 10 to 46 and 2.0 at cut 58, each receiver decoding at its sender's step.
    A plan that kept step 1.0 with decode coded would run an arm nobody measured, and one that took the paired steps
    for a prefill-only ring would code its prompts twice as finely at seven cuts and four times as coarsely at one."""
    cuts = dataclasses.replace(CODECS[PRO_0813_ID], state_folder=state_folder(tmp_path, PRO_0813_CUTS))

    plans = [codec_plan(cuts, ring(coded), index) for index in range(len(STAGES))]

    sent = [plan.steps[Side.ENCODE, Operation.PREFILL] for plan in plans[:-1] if plan is not None]
    received = [plan.steps[Side.DECODE, Operation.PREFILL] for plan in plans[1:] if plan is not None]
    assert (sent, received) == (prompt_steps, prompt_steps)


@pytest.mark.unit
@pytest.mark.assertion("ACODEC-4")
@pytest.mark.parametrize(
    ("prompt_cuts", "files", "match"),
    [
        (None, PRO_0813_CUTS, "has no fitted activation codec"),
        (PRO_0813_CUTS[1:], PRO_0813_CUTS, "no prefill step at layer 4"),
        (PRO_0813_CUTS, PRO_0813_CUTS[1:], r"lacks b4\.pt; fetch"),
    ],
    ids=["no codec", "a cut without a step", "a missing state file"],
)
def test_a_ring_that_codes_its_frames_is_refused_without_the_state_it_needs(tmp_path, prompt_cuts, files, match):
    """A coded ring's head is refused by codec_state_missing, before any weight loads, for a model with no codec, a
    cut its table has no step for, and a state folder without the cut's file; serving on would send rows its successor
    can't rebuild."""
    folder = state_folder(tmp_path, files)
    cuts = (
        None
        if prompt_cuts is None
        else CodecCuts(
            prompt_steps=dict.fromkeys(prompt_cuts, 1.0),
            generated_steps=dict.fromkeys(PRO_0813_CUTS, 0.3),
            state_folder=folder,
        )
    )
    with pytest.raises(CodecRefusedError, match=f"codec_state_missing: .*{match}"):
        codec_plan(cuts, ring(frozenset({Operation.PREFILL})), 0)


@pytest.mark.unit
@pytest.mark.assertion("ACODEC-4")
def test_a_ring_that_codes_no_frames_loads_no_codec():
    """With both flags off a stage plans no codec, even for a model with none, so it loads no state and captures no
    codec graph; a plan here would refuse every raw ring of a model without a fitted codec."""
    assert codec_plan(None, ring(frozenset()), 1) is None


TINY_SPEC = DeepSeekV4Plugin().spec(MODEL_ID)
TINY_WIDTH = math.prod(TINY_SPEC.position_shape)
# why: a body stage of the tiny that decodes prefill frames at layer 2, on the CPU, where only its layout runs
RECEIVER = FrameCodec(
    TINY_SPEC,
    head=False,
    copies=CpuBackend(),
    activation=ActivationCodec(
        CpuBackend(),
        torch.zeros(TINY_SPEC.vocab_size, TINY_SPEC.position_shape[1], dtype=torch.bfloat16),
        receive=CutState(
            mu_h=torch.zeros(TINY_WIDTH),
            mu_e=torch.zeros(TINY_SPEC.position_shape[1], dtype=torch.bfloat16),
            w=torch.zeros(TINY_SPEC.position_shape[1], TINY_WIDTH, dtype=torch.bfloat16),
            v=torch.eye(TINY_WIDTH, dtype=torch.bfloat16),
            root_energy=torch.tensor(1.0),
            root_mean=torch.tensor(1.0),
        ),
        send=None,
        steps={(Side.DECODE, Operation.PREFILL): 1.0},
        max_rows={Operation.PREFILL: 16},
    ),
)
# why: two prompts, one from position 0, whose first row travels exact, and one from position 64, all coded
PROMPTS = (
    PlanRow(session_id="s-1", session_epoch=1, start_position=0, position_count=3, tap_count=3, token_ids=(5, 6, 7)),
    PlanRow(session_id="s-2", session_epoch=1, start_position=64, position_count=2, tap_count=2, token_ids=(8, 9)),
)
GAIN = ("gain", Dtype.BF16, (4,), Codec.RAW)
EXACT = ("exact_hidden", Dtype.BF16, (1, 4, 256), Codec.RAW)
SYMBOLS = ("symbols", Dtype.U8, (2, 4, 4, 256), Codec.ANS)


def frame(operation: Operation, tensors: tuple[tuple[str, Dtype, tuple[int, ...], Codec], ...]) -> bytes:
    """A frame of the two prompts' plan whose payload holds `tensors` back to back, a raw one at its shape's bytes and
    an ANS stream at 24, which keeps a raw tensor after it aligned."""
    descriptors = []
    offset = 0
    for name, dtype, shape, codec in tensors:
        length = 24 if codec is Codec.ANS else math.prod(shape) * (1 if dtype is Dtype.U8 else 2)
        descriptors.append(
            TensorDescriptor(name=name, dtype=dtype, shape=shape, codec=codec, byte_offset=offset, byte_length=length)
        )
        offset += length
    plan = Plan(ring_epoch=1, fencing_token=1, plan_id=1, operation=operation, rows=PROMPTS, released_sessions=())
    return encode_frame(FrameHeader(plan=plan, tensors=tuple(descriptors), stage_stamps=()), bytes(offset))


@pytest.mark.unit
@pytest.mark.assertion("ACODEC-5")
def test_a_coded_prompt_frame_is_taken_in_the_coded_layout():
    """A stage that decodes prefill frames takes a prompt frame laid out as the codec sends it: one gain a coded
    position, each prompt row's position 0 exact, then the coded positions' symbols as one ANS stream. A receiver that
    counted a row's position 0 as coded, or read the tensors in another order, refuses the sender's frames."""
    work = RECEIVER.decode(frame(Operation.PREFILL, (GAIN, EXACT, SYMBOLS)), 0)
    assert work.plan.rows == PROMPTS


@pytest.mark.unit
@pytest.mark.assertion("ACODEC-5")
@pytest.mark.parametrize(
    ("operation", "tensors"),
    [
        (Operation.PREFILL, (("hidden", Dtype.BF16, (5, 4, 256), Codec.RAW),)),
        (Operation.PREFILL, (GAIN, SYMBOLS)),
        (Operation.PREFILL, (GAIN, SYMBOLS, EXACT)),
        (Operation.DECODE, (GAIN, EXACT, SYMBOLS)),
    ],
    ids=["raw rows", "no exact row", "exact row last", "a coded decode frame"],
)
def test_any_other_layout_is_refused_as_a_payload_mismatch(operation, tensors):
    """The frame's layout comes from the plan, never the stream: raw rows where the profile codes prefill, a coded
    frame without its exact row or in another order, and a coded frame of an operation the profile sends raw are each
    refused by payload_mismatch, rather than decoded into rows at the wrong positions."""
    with pytest.raises(FrameRefusedError, match="payload_mismatch"):
        RECEIVER.decode(frame(operation, tensors), 0)


@pytest.mark.unit
@pytest.mark.assertion("ACODEC-8")
@pytest.mark.parametrize(
    ("started", "coder"),
    [(None, ActivationCoder.TABLE_ANS), (ActivationCoder.NVCOMP, ActivationCoder.NVCOMP)],
    ids=["the-models-own", "started-with-nvcomp"],
)
def test_a_stage_codes_with_the_coder_it_was_started_with_or_else_the_models(tmp_path, started, coder):
    """Pro's stages code with the table ANS, its own coder, unless started with another, which every stage of the ring
    then takes, the head's encode and the tail's decode alike; a plan that ignored the start would code one end of a
    hop with one coder and the other end with the other."""
    cuts = dataclasses.replace(CODECS[PRO_0813_ID], state_folder=state_folder(tmp_path, PRO_0813_CUTS))
    plans = [codec_plan(cuts, ring(BOTH), index, coder=started) for index in (0, len(STAGES) - 1)]
    assert all(plan is not None and plan.coder is coder for plan in plans)


@pytest.mark.unit
@pytest.mark.assertion("ACODEC-5")
def test_each_side_checks_its_own_coding_steps():
    """A stage whose codec holds only receive steps sends raw hidden rows instead of encoding on a missing send cut,
    and a stage holding only send steps accepts raw incoming frames and refuses coded ones as payload_mismatch."""
    plan = Plan(
        ring_epoch=1, fencing_token=1, plan_id=1, operation=Operation.PREFILL, rows=PROMPTS, released_sessions=()
    )
    hidden = torch.zeros((5, *TINY_SPEC.position_shape), dtype=torch.bfloat16)
    encoded = RECEIVER.encode_rows(hidden, None, plan)
    assert list(encoded) == ["hidden"]
    assert encoded["hidden"] is hidden

    sender = FrameCodec(
        TINY_SPEC,
        head=False,
        copies=CpuBackend(),
        activation=ActivationCodec(
            CpuBackend(),
            torch.zeros(TINY_SPEC.vocab_size, TINY_SPEC.position_shape[1], dtype=torch.bfloat16),
            receive=None,
            send=CutState(
                mu_h=torch.zeros(TINY_WIDTH),
                mu_e=torch.zeros(TINY_SPEC.position_shape[1], dtype=torch.bfloat16),
                w=torch.zeros(TINY_SPEC.position_shape[1], TINY_WIDTH, dtype=torch.bfloat16),
                v=torch.eye(TINY_WIDTH, dtype=torch.bfloat16),
                root_energy=torch.tensor(1.0),
                root_mean=torch.tensor(1.0),
            ),
            steps={(Side.ENCODE, Operation.PREFILL): 1.0},
            max_rows={Operation.PREFILL: 16},
        ),
    )
    raw = (("hidden", Dtype.BF16, (5, 4, 256), Codec.RAW),)
    assert sender.decode(frame(Operation.PREFILL, raw), 0).plan.rows == PROMPTS
    with pytest.raises(FrameRefusedError, match="payload_mismatch"):
        sender.decode(frame(Operation.PREFILL, (GAIN, EXACT, SYMBOLS)), 0)


@pytest.mark.unit
@pytest.mark.assertion("ACODEC-4")
def test_codec_plan_graph_count_counts_only_coded_side_operation_pairs(tmp_path):
    """CodecPlan.graph_count counts graphs from the coded (side, operation) pairs in steps: symmetric body plans match
    both sides across every operation, and asymmetric plans count only the pairs each side codes."""
    folder = state_folder(tmp_path, PRO_0813_CUTS)
    symmetric = CodecPlan(
        folder=folder,
        receive=4,
        send=10,
        embedding=None,
        steps={
            (Side.DECODE, Operation.PREFILL): 1.0,
            (Side.DECODE, Operation.DECODE): 0.3,
            (Side.ENCODE, Operation.PREFILL): 1.0,
            (Side.ENCODE, Operation.DECODE): 0.2,
        },
        max_rows={Operation.PREFILL: 16, Operation.DECODE: 4},
    )
    asymmetric = dataclasses.replace(
        symmetric,
        steps={(Side.DECODE, Operation.PREFILL): 1.0, (Side.ENCODE, Operation.DECODE): 0.2},
    )
    assert symmetric.graph_count() == 6
    assert asymmetric.graph_count() == 3
