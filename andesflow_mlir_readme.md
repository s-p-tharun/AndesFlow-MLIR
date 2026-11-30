# AndesFlow-MLIR

A 3-stage progressive lowering compiler pass built on **LLVM/MLIR 23** targeting the **AndesCore™ NX27V** (64-bit RISC-V `RV64IM`) processor for Edge AI workloads.

---

## Why MLIR & Progressive Lowering?

### Solving the LLVM Bottleneck Problem
Traditional compilers lower high-level code directly into a single, rigid low-level representation (LLVM IR) too early, losing valuable domain context. **MLIR (Multi-Level Intermediate Representation)** solves this by introducing **Dialects**—multiple abstraction levels that allow optimizations to happen at the exact level where they make the most sense:

* **High Level:** Fuse AI layers and tensor operations.
* **Middle Level (`arith` / `func`):** Simplify quantized integer math *(where AndesFlow-MLIR operates)*.
* **Low Level (`llvm`):** Convert to LLVM IR and generate target RISC-V machine code.

Instead of optimizing everything in one giant jump, **Progressive Lowering** optimizes one abstraction level at a time.

### Why Target AndesCore™ NX27V?
AndesCore™ processors (such as the **NX27V**) are widely deployed in Edge AI and embedded RISC-V systems where clock cycles and power efficiency are critical. Optimizing quantized integer math before hardware instruction selection directly reduces execution latency and energy consumption on the core.

---

## Engineering Workflow

Rather than downloading a 10+ GB AI front-end (such as Torch-MLIR or ONNX-MLIR) just to generate input IR for middle-end pass testing, I wrote a lightweight, human-readable quantized AI layer directly in MLIR (`test.mlir`):

```text
test.mlir (Custom Quantized AI Layer)
   │
   ▼
AndesQuantPass.cpp ──► Compiled via CMake & GCC into libAndesQuantPass.so
   │
   ▼
mlir-opt-23 ─────────► Runs Stage 1 (Identity Cleanup) & Stage 2 (Strength Reduction)
   │
   ▼
mlir-translate-23 & llc-23 ──► Stage 3 Lowers to LLVM IR & RV64IM Assembly (andes_nx27v.s)
```

---

## Core C++ & MLIR Concepts Applied

Building `AndesQuantPass.cpp` as an out-of-tree MLIR plugin involved applying several core C++ and MLIR compiler patterns:

1. **Dialect Operation Transformation:** Matching `mlir::arith::MulIOp` nodes and rewriting valid candidates into `mlir::arith::ShLIOp`.
2. **Pass Inheritance:** Inheriting from `PassWrapper<AndesQuantPass, OperationPass<func::FuncOp>>` and overriding `runOnOperation()` to encapsulate function-level optimization logic.
3. **Type Deduction (`auto`):** Automatically resolving operand and operation types from the right-hand side expressions.
4. **Safe Casting:** Inspecting SSA producer operations safely using `getDefiningOp<arith::ConstantIntOp>()` to verify constant operands without null-pointer crashes.
5. **IR Traversal with Lambdas:** Using C++ lambda callbacks inside `func.walk(...)` to scan every multiplication instruction across the function.
6. **Safe Graph Rewriting (`OpBuilder` + `replaceAllUsesWith` + `SmallVector`):** Inserting new shift operations with `OpBuilder`, rewiring downstream consumers via `replaceAllUsesWith()`, and collecting replaced instructions in a `SmallVector` for deferred deletion after the walk completes (preventing iterator invalidation).

---

## How the 3-Stage Pipeline Works (With Verification Outputs)

### Baseline: Unoptimized Sample AI Layer (`test.mlir`)
First, `mlir-opt-23` loads the out-of-tree plugin (`libAndesQuantPass.so`) and scans `@andes_quant_layer`. In the unoptimized IR, redundant multiplications like `%0 = arith.muli %arg0, %c1_i32 : i32` and power-of-2 multiplications (`* 8`, `* 4`) are still present:

<img width="930" height="644" alt="image" src="https://github.com/user-attachments/assets/f959e5b9-a1ea-444f-a2c7-a08188aa163d" />


---

### Stage 1: Algebraic Cleanup (Identity Elimination)
Multiplying any integer by `1` (`x * 1` or `1 * x`) never changes its value. Stage 1 detects identity multiplications, bypasses them by wiring `%arg0` directly into downstream instructions, and erases the redundant `arith.muli` operation—while leaving adjacent additions (`%arg0 + 1`) untouched:

<img width="940" height="509" alt="image" src="https://github.com/user-attachments/assets/66f3fc89-3754-494f-9d09-97128c678d1a" />


---

### Stage 2: Hardware-Aware Strength Reduction
Stage 2 acts as a hardware-aware **traffic controller** between two execution circuits on the RISC-V NX27V processor:

| Hardware Circuit | RISC-V Instruction | Execution Cost | When Used by Stage 2 |
| :--- | :--- | :--- | :--- |
| **Multiplier Circuit** | `MUL` / `MULW` | Multi-clock cycle, higher power | Non-powers of 2 (`* 7`, `* 9`) where simple bit-shifting is invalid |
| **Barrel Shifter Circuit** | `SLLI` (`arith.shli`) | **1 clock cycle**, minimal power | Powers of 2 (`* 8` $\rightarrow$ `<< 3`, `* 4` $\rightarrow$ `<< 2`) detected via `(val > 1) && ((val & (val - 1)) == 0)` |

As shown below, `* 8` and `* 4` are converted into `arith.shli`, while `* 7` and `* 9` remain `arith.muli` to guarantee exact arithmetic accuracy:

<img width="940" height="643" alt="image" src="https://github.com/user-attachments/assets/13f9e7f3-b321-4b50-94e5-6fdb0ffabad9" />


---

### Stage 3: Canonicalization & Target RISC-V Lowering
Unused constants left behind by earlier stages (such as `%c4_i32`) are cleaned up via `--canonicalize`, translated to LLVM IR (`mlir-translate-23`), and compiled via `llc-23` (`-mtriple=riscv64-unknown-linux-gnu -mattr=+m`) into `andes_nx27v.s`.

In the final `RV64IM` assembly, power-of-2 multiplications appear as single-cycle `slli` instructions, LLVM further decomposes `* 7` and `* 9` into shift-add/subtract sequences, and `arith.maxsi` lowers into a branchless 3-instruction ReLU (`sgtz`, `neg`, `and`):

<img width="940" height="611" alt="image" src="https://github.com/user-attachments/assets/accea9da-ce29-4d5c-bf52-52ea734e2d1f" />


---

## Build & Run Commands

### 1. Build the Out-of-Tree Plugin
```bash
mkdir -p build && cd build
cmake .. -DLLVM_DIR=/usr/lib/llvm-23/lib/cmake/llvm -DMLIR_DIR=/usr/lib/llvm-23/lib/cmake/mlir
cmake --build .
cd ..
```

### 2. Run Stages 1 & 2 (MLIR Optimization)
```bash
mlir-opt-23 --load-pass-plugin=./build/libAndesQuantPass.so \
  --pass-pipeline="builtin.module(func.func(andes-quant-opt))" \
  test.mlir
```

### 3. Run Stage 3 (Generate `andes_nx27v.s` RISC-V Assembly)
```bash
mlir-opt-23 --load-pass-plugin=./build/libAndesQuantPass.so \
  --pass-pipeline="builtin.module(func.func(andes-quant-opt,canonicalize),convert-arith-to-llvm,convert-func-to-llvm,reconcile-unrealized-casts)" \
  test.mlir | mlir-translate-23 --mlir-to-llvmir | llc-23 -mtriple=riscv64-unknown-linux-gnu -mattr=+m -o andes_nx27v.s && cat andes_nx27v.s
```
