import math


def assert_aligned_accuracy(case, output, errors):
    for name in ("megatron", "sglang", "sglang_masked", "sglang_packed"):
        if name not in errors:
            continue
        for metric, aligned, baseline in zip(
            ("mean_abs_diff", "max_abs_diff"), errors["aligned"], errors[name], strict=True
        ):
            context = f"{case}, output={output}, {metric}: aligned={aligned}, {name}={baseline}"
            assert math.isfinite(aligned) and math.isfinite(baseline), context
            assert aligned == baseline == 0 or aligned < 10 * baseline, (
                f"{context}, expected aligned < 10 * {name} or both zero"
            )
