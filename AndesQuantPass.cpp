#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Tools/Plugins/PassPlugin.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

namespace {
struct AndesQuantPass
    : public PassWrapper<AndesQuantPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AndesQuantPass)

  StringRef getArgument() const final { return "andes-quant-opt"; }
  StringRef getDescription() const final {
    return "Progressive lowering pass targeting AndesCore NX27V";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, func::FuncDialect>();
  }

  // Helper: Returns true if val is 2, 4, 8, 16, ...
  static bool isPowerOfTwo(int64_t val) {
    return val > 1 && (val & (val - 1)) == 0;
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    llvm::errs() << "[AndesFlow-MLIR] Running Stages 1 & 2 on: @"
                 << func.getName() << "\n";

    // =========================================================================
    // STAGE 1: Identity Elimination (Delete useless x * 1)
    // =========================================================================
    SmallVector<arith::MulIOp> stage1Erase;
    func.walk([&](arith::MulIOp mulOp) {
      if (auto rhsConst =
              mulOp.getRhs().getDefiningOp<arith::ConstantIntOp>()) {
        if (rhsConst.value() == 1) {
          mulOp.getResult().replaceAllUsesWith(mulOp.getLhs());
          stage1Erase.push_back(mulOp);
          return;
        }
      }
      if (auto lhsConst =
              mulOp.getLhs().getDefiningOp<arith::ConstantIntOp>()) {
        if (lhsConst.value() == 1) {
          mulOp.getResult().replaceAllUsesWith(mulOp.getRhs());
          stage1Erase.push_back(mulOp);
          return;
        }
      }
    });
    for (arith::MulIOp op : stage1Erase) {
      op.erase();
    }

    // =========================================================================
    // STAGE 2: Strength Reduction (Power-of-2 muli -> 1-cycle arith.shli)
    // =========================================================================
    SmallVector<arith::MulIOp> stage2Erase;
    func.walk([&](arith::MulIOp mulOp) {
      Value dataInput;
      int64_t constVal = 0;

      // Check if right-hand side is a constant integer
      if (auto rhsConst =
              mulOp.getRhs().getDefiningOp<arith::ConstantIntOp>()) {
        dataInput = mulOp.getLhs();
        constVal = rhsConst.value();
      }
      // Otherwise check if left-hand side is a constant integer
      else if (auto lhsConst =
                   mulOp.getLhs().getDefiningOp<arith::ConstantIntOp>()) {
        dataInput = mulOp.getRhs();
        constVal = lhsConst.value();
      } else {
        return; // Neither input is a constant, leave untouched
      }

      // Only convert powers of 2 (leaves *7 and *9 safely untouched)
      if (!isPowerOfTwo(constVal)) {
        return;
      }

      int64_t shiftAmount = llvm::Log2_64(static_cast<uint64_t>(constVal));
      OpBuilder builder(mulOp);
      Location loc = mulOp.getLoc();
      Type intType = mulOp.getType();

      // Create the shift-amount constant (type first, value second)
      Value shiftConst =
          arith::ConstantIntOp::create(builder, loc, intType, shiftAmount);
      // Create the new left-shift instruction
      Value shlOp = arith::ShLIOp::create(builder, loc, dataInput, shiftConst);

      // Rewire downstream instructions to use the fast bit-shift
      mulOp.getResult().replaceAllUsesWith(shlOp);
      stage2Erase.push_back(mulOp);
    });
    for (arith::MulIOp op : stage2Erase) {
      op.erase();
    }
  }
};
} // namespace

extern "C" LLVM_ATTRIBUTE_WEAK ::mlir::PassPluginLibraryInfo
mlirGetPassPluginInfo() {
  return {MLIR_PLUGIN_API_VERSION, "AndesQuantPass", LLVM_VERSION_STRING,
          []() { PassRegistration<AndesQuantPass>(); }};
}
