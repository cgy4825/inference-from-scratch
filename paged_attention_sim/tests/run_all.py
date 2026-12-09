"""跑全部测试。

用法::

    python -m paged_attention_sim.tests.run_all

两组测试：
  1. test_invariants     —— 每步的不变量（守恒、引用计数一致性、块表长度）
  2. test_against_vllm   —— 与真机实测数据的校验（每 token 字节数、并发公式）

退出码：0 全部通过，1 有失败。
"""

from __future__ import annotations

import sys

from . import test_against_vllm, test_invariants


def main() -> None:
    print("=" * 78)
    print(" 模拟器测试套件")
    print("=" * 78)

    errors = 0
    errors += test_invariants.test_all_scenarios()
    errors += test_invariants.test_preemption_off()

    print("\n" + "=" * 78)
    print("校验：与真机数据对照")
    print("=" * 78)
    errors += test_against_vllm.test_bytes_per_token()
    errors += test_against_vllm.test_concurrency_formula()
    errors += test_against_vllm.test_block_bytes()
    errors += test_against_vllm.test_simulator_scaling()

    print("\n" + "=" * 78)
    if errors == 0:
        print(" ✅ 全部测试通过（不变量 + 真机数据校验）")
    else:
        print(f" ❌ 共 {errors} 处失败")
    print("=" * 78)
    sys.exit(0 if errors == 0 else 1)


if __name__ == "__main__":
    main()
