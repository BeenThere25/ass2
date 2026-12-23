
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.math.BigDecimal;
import java.math.RoundingMode;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

import memory.SharedMatrix;
import parser.SynapseException;
import spl.synapse.Activation;
import spl.synapse.kernel.KernelTask;
import spl.synapse.kernel.Kernels;
import spl.synapse.kernel.UnitRange;

public class KernelsTest {

        final int BLOCK_SIZE = 32;

        private double[][] roundVals(double[][] matrix) {
                double[][] ret = new double[matrix.length][matrix[0].length];
                for (int i = 0; i < matrix.length; i++) {
                        for (int j = 0; j < matrix[0].length; j++) {
                                ret[i][j] = BigDecimal.valueOf(matrix[i][j]).setScale(6, RoundingMode.HALF_UP)
                                                .stripTrailingZeros().doubleValue();
                        }
                }
                return ret;
        }

        private static void assertE8(SynapseException actual, String expectedTarget) {
                SynapseException expected = SynapseException.nonFinite(expectedTarget);
                assertEquals(expected.getCode(), actual.getCode());
                assertEquals(expected.getAt(), actual.getAt());
                assertEquals(expected.getMessage(), actual.getMessage());
        }

        // --- loss ---

        @Tag("loss")
        @Test
        void testLoss_normalBatch() {
                double[][] zvals = {
                                { 0, 0, 0.5 },
                                { 0.5, 0.5, -0.5 },
                                { 0.5, -0.5, 1.5 },
                                { 1, 0, 0.5 } };
                SharedMatrix z = new SharedMatrix(zvals);
                int[] labels = { 0, 1, 1, 0 };
                int offset = 0;
                SharedMatrix losses = new SharedMatrix(4, 1);
                UnitRange body = Kernels.loss(z, labels, offset, losses);
                KernelTask task = new KernelTask(4, 0, 3, body);
                task.run();
                double[][] expectedVals = {
                                { 0.5 + StrictMath.log(StrictMath.exp(-0.5) + StrictMath.exp(-0.5) + 1.0) },
                                { StrictMath.log(2.0 + StrictMath.exp(-1.0)) },
                                { 2.0 + StrictMath.log(1.0 + StrictMath.exp(-1.0) + StrictMath.exp(-2.0)) },
                                { StrictMath.log(1.0 + StrictMath.exp(-1.0) + StrictMath.exp(-0.5)) }
                };
                double[][] expectedRounded = roundVals(expectedVals);
                double[][] actual = roundVals(losses.readRowMajor());
                assertArrayEquals(expectedRounded, actual);
        }

        @Tag("loss")
        @Test
        void testLoss_nonZeroOffset() {
                double[][] zvals = {
                                { 0, 0, 0.5 },
                                { 0.5, 0.5, -0.5 },
                                { 0.5, -0.5, 1.5 },
                                { 1, 0, 0.5 } };
                SharedMatrix z = new SharedMatrix(zvals);
                int[] labels = { 0, 1, 1, 0 };
                int offset = 2;
                SharedMatrix losses = new SharedMatrix(4, 1);
                UnitRange body = Kernels.loss(z.view(2, 3), labels, offset, losses.view(2, 3));
                KernelTask task = new KernelTask(2, 0, 1, body);
                task.run();
                double[][] expectedVals = {
                                { 0 },
                                { 0 },
                                { 2.0 + StrictMath.log(1.0 + StrictMath.exp(-1.0) + StrictMath.exp(-2.0)) },
                                { StrictMath.log(1.0 + StrictMath.exp(-1.0) + StrictMath.exp(-0.5)) }
                };
                double[][] expectedRounded = roundVals(expectedVals);
                double[][] actual = roundVals(losses.readRowMajor());
                assertArrayEquals(expectedRounded, actual);
        }

        @Tag("loss")
        @Test
        void testLoss_singleRowRange() {
                double[][] zvals = {
                                { 0, 0, 0.5 },
                                { 0.5, 0.5, -0.5 },
                                { 0.5, -0.5, 1.5 },
                                { 1, 0, 0.5 } };
                SharedMatrix z = new SharedMatrix(zvals);
                int[] labels = { 0, 1, 1, 0 };
                int offset = 2;
                SharedMatrix losses = new SharedMatrix(4, 1);
                UnitRange body = Kernels.loss(z.view(2, 3), labels, offset, losses.view(2, 3));
                KernelTask task = new KernelTask(1, 0, 0, body);
                task.run();
                double[][] expectedVals = {
                                { 0 },
                                { 0 },
                                { 2.0 + StrictMath.log(1.0 + StrictMath.exp(-1.0) + StrictMath.exp(-2.0)) },
                                { 0 }
                };
                double[][] expectedRounded = roundVals(expectedVals);
                double[][] actual = roundVals(losses.readRowMajor());
                assertArrayEquals(expectedRounded, actual);
        }

        @Tag("loss")
        @Test
        void testLoss_largeValuesRowMaxOverflowGuard() {
                double[][] zvals = {
                                { 1000.0, 1000.0, 999.5 },
                                { 1e6, 1e6 - 1.0, -1e6 }
                };
                SharedMatrix z = new SharedMatrix(zvals);
                int[] labels = { 0, 1 };
                SharedMatrix losses = new SharedMatrix(2, 1);

                UnitRange body = Kernels.loss(z, labels, 0, losses);
                KernelTask task = new KernelTask(2, 0, 1, body);
                assertDoesNotThrow(task::run);

                double[][] expectedVals = {
                                { StrictMath.log(2.0 + StrictMath.exp(-0.5)) },
                                { (1e6 + StrictMath.log(1.0 + StrictMath.exp(-1.0) + StrictMath.exp(-2e6)))
                                                - (1e6 - 1.0) }
                };
                assertArrayEquals(roundVals(expectedVals), roundVals(losses.readRowMajor()));
        }

        @Tag("loss")
        @Test
        void testLoss_diffFromMaxOverflowThrowsE8() {
                // m = 1e308, z[0] = -1e308 -> m - z[0] = 2e308 -> +Infinity
                SharedMatrix losses = new SharedMatrix(1, 1);
                int[] labels = { 0 };
                SharedMatrix z = new SharedMatrix(new double[][] { { -1e308, 1e308 } });

                KernelTask task = new KernelTask(0, 0, 0, Kernels.loss(z, labels, 0, losses));
                SynapseException ex = assertThrows(SynapseException.class, task::run);
                assertE8(ex, "loss");
        }

        @Tag("loss")
        @Test
        void testLoss_largeNegativeTargetOverflowThrowsE8() {
                // m = 0.0, z[0] = -Double.MAX_VALUE; if sum underflows or subtraction overflows
                // in (m + logSumExp) - z[y]
                // Here m = Double.MAX_VALUE and z[0] = -Double.MAX_VALUE guarantees +Infinity
                // in every evaluation order.
                SharedMatrix losses = new SharedMatrix(1, 1);
                int[] labels = { 0 };
                SharedMatrix z = new SharedMatrix(new double[][] { { -Double.MAX_VALUE, 0.0, Double.MAX_VALUE } });

                KernelTask task = new KernelTask(0, 0, 0, Kernels.loss(z, labels, 0, losses));
                SynapseException ex = assertThrows(SynapseException.class, task::run);
                assertE8(ex, "loss");
        }

        @Tag("loss")
        @Test
        void testLoss_negativeAndZeroLogits() {
                double[][] zvals = {
                                { 0.0, 0.0, 0.0 },
                                { -1.0, -2.0, -3.0 },
                                { -5.0, -1.0, 0.0 },
                                { -1000.0, -1000.0, -1001.0 }
                };
                int[] labels = { 1, 0, 0, 2 };
                int offset = 0;
                SharedMatrix z = new SharedMatrix(zvals);
                SharedMatrix losses = new SharedMatrix(4, 1);
                UnitRange body = Kernels.loss(z, labels, offset, losses);
                KernelTask task = new KernelTask(4, 0, 3, body);
                task.run();
                double[][] expectedVals = {
                                { StrictMath.log(3.0) },
                                { StrictMath.log(1.0 + StrictMath.exp(-1.0) + StrictMath.exp(-2.0)) },
                                { StrictMath.log(StrictMath.exp(-5.0) + StrictMath.exp(-1.0) + 1.0) + 5.0 },
                                { (-1000.0 + StrictMath.log(2.0 + StrictMath.exp(-1.0))) - (-1001.0) }
                };
                double[][] expectedRounded = roundVals(expectedVals);
                double[][] actual = roundVals(losses.readRowMajor());
                assertArrayEquals(expectedRounded, actual);
        }

        @Test
        @Tag("bgradpartial")
        void testBgradPartial_normalBatch() {
                int numCols = 2;
                int blocksNum = (4 + BLOCK_SIZE - 1) / BLOCK_SIZE;
                SharedMatrix blocks = new SharedMatrix(blocksNum, numCols);
                double[][] gVals = {
                                { 1.0, 2.0 },
                                { 3.0, 4.0 },
                                { 5.0, 6.0 },
                                { 7.0, 8.0 }
                };
                SharedMatrix g = new SharedMatrix(gVals);

                double[][] expectedBlocks = new double[blocksNum][numCols];
                for (int r = 0; r <= 3; r++) {
                        expectedBlocks[0][0] += gVals[r][0];
                        expectedBlocks[0][1] += gVals[r][1];
                }

                UnitRange body = Kernels.bgradPartial(g, blocks);
                KernelTask task = new KernelTask(0, 0, 0, body);
                task.run();

                assertArrayEquals(roundVals(expectedBlocks), roundVals(blocks.readRowMajor()));
        }

        @Test
        @Tag("bgradpartial")
        void testBgradPartial_singleRowAndSingleColumn() {
        }

        @Test
        @Tag("bgradpartial")
        void testBgradPartial_subRangeExecution() {
        }

        @Test
        @Tag("bgradpartial")
        void testBgradPartial_multipleWorkersOrDisjointRanges() {
        }

        @Test
        @Tag("bgradpartial")
        void testBgradPartial_zeroGradients() {
        }

        @Test
        @Tag("bgradpartial")
        void testBgradPartial_negativeAndMixedGradients() {
        }

        @Test
        @Tag("bgradpartial")
        void testBgradPartial_nanInInputThrowsE8() {
        }

        @Test
        @Tag("bgradpartial")
        void testBgradPartial_positiveInfinityInInputThrowsE8() {
        }

        @Test
        @Tag("bgradpartial")
        void testBgradPartial_negativeInfinityInInputThrowsE8() {
        }

        @Test
        @Tag("bgradpartial")
        void testBgradPartial_overflowSumThrowsE8() {
        }

        @Test
        @Tag("bgradpartial")
        void testBgradPartial_invalidRowRangeOutOfBounds() {
        }

        @Test
        @Tag("bgradpartial")
        void testBgradPartial_dimensionMismatch() {
        }

        @Test
        @Tag("backprop")
        void testBackprop_normalBatch() {
                SharedMatrix gPrev = new SharedMatrix(4, 3);
                double[][] expectedGPrev = {
                                { 0.0, 0.0, 0.0 },
                                { 0.25, -0.25, 0.0 },
                                { (1.0 / (1.0 + StrictMath.exp(-1.0))) / 2.0, 0.0, 0.0 },
                                { (1.0 / (1.0 + StrictMath.exp(-2.0)) - 1.0) / 2.0, 0.0, 0.0 }
                };
                double[][] zPrevVals = {
                                { 0, 0, 0.5 },
                                { 0.5, 0.5, -0.5 },
                                { 0.5, -0.5, 1.5 },
                                { 1, 0, 0.5 } };
                double[][] aPrevVals = {
                                { 0.0, 0.0, 0.5 },
                                { 0.5, 0.5, 0.0 },
                                { 0.5, 0.0, 1.5 },
                                { 1.0, 0.0, 0.5 } };
                SharedMatrix aPrev = new SharedMatrix(aPrevVals);
                SharedMatrix zPrev = new SharedMatrix(zPrevVals);
                double B = 4.0;
                double p2_0 = 1.0 / (1.0 + StrictMath.exp(-1.0)); // ~0.731059
                double p2_1 = 1.0 - p2_0; // ~0.268941
                double p3_0 = 1.0 / (1.0 + StrictMath.exp(-2.0)); // ~0.880797
                double p3_1 = 1.0 - p3_0;
                double[][] gVals = {
                                { (0.5 - 1.0) / B, (0.5 - 0.0) / B },
                                { (0.5 - 0.0) / B, (0.5 - 1.0) / B },
                                { (p2_0 - 0.0) / B, (p2_1 - 1.0) / B },
                                { (p3_0 - 1.0) / B, (p3_1 - 0.0) / B }
                };
                SharedMatrix g = new SharedMatrix(gVals);
                double[][] wVals = {
                                { 1.0, -1.0 },
                                { -1.0, 1.0 },
                                { 0.5, 0.5 }
                };
                SharedMatrix w = new SharedMatrix(wVals);
                Activation activation = Activation.RELU;
                UnitRange body = Kernels.backprop(g, w, zPrev, aPrev, activation, gPrev);
                KernelTask task = new KernelTask(0, 0, 3, body);
                task.run();
                assertArrayEquals(roundVals(expectedGPrev), roundVals(gPrev.readRowMajor()));
        }

        @Test
        @Tag("backprop")
        void testBackprop_singleRowAndSingleColumn() {
                SharedMatrix g = new SharedMatrix(new double[][] { { 0.5 } });
                SharedMatrix w = new SharedMatrix(new double[][] { { 2.0 } });
                SharedMatrix zPrev = new SharedMatrix(new double[][] { { 1.0 } });
                SharedMatrix aPrev = new SharedMatrix(new double[][] { { 1.0 } });
                SharedMatrix gPrev = new SharedMatrix(1, 1);

                UnitRange body = Kernels.backprop(g, w, zPrev, aPrev, Activation.RELU, gPrev);
                new KernelTask(0, 0, 0, body).run();
                double[][] expected = { { 1.0 } };
                assertArrayEquals(roundVals(expected), roundVals(gPrev.readRowMajor()));
        }

        @Test
        @Tag("backprop")
        void testBackprop_subRangeExecution() {
                SharedMatrix gPrev = new SharedMatrix(4, 3);
                double[][] expectedGPrev = {
                                { 0.0, 0.0, 0.0 },
                                { 0, 0, 0.0 },
                                { (1.0 / (1.0 + StrictMath.exp(-1.0))) / 2.0, 0.0, 0.0 },
                                { (1.0 / (1.0 + StrictMath.exp(-2.0)) - 1.0) / 2.0, 0.0, 0.0 }
                };
                double[][] zPrevVals = {
                                { 0, 0, 0.5 },
                                { 0.5, 0.5, -0.5 },
                                { 0.5, -0.5, 1.5 },
                                { 1, 0, 0.5 } };
                double[][] aPrevVals = {
                                { 0.0, 0.0, 0.5 },
                                { 0.5, 0.5, 0.0 },
                                { 0.5, 0.0, 1.5 },
                                { 1.0, 0.0, 0.5 } };
                SharedMatrix aPrev = new SharedMatrix(aPrevVals);
                SharedMatrix zPrev = new SharedMatrix(zPrevVals);
                double B = 4.0;
                double p2_0 = 1.0 / (1.0 + StrictMath.exp(-1.0)); // ~0.731059
                double p2_1 = 1.0 - p2_0; // ~0.268941
                double p3_0 = 1.0 / (1.0 + StrictMath.exp(-2.0)); // ~0.880797
                double p3_1 = 1.0 - p3_0;
                double[][] gVals = {
                                { (0.5 - 1.0) / B, (0.5 - 0.0) / B },
                                { (0.5 - 0.0) / B, (0.5 - 1.0) / B },
                                { (p2_0 - 0.0) / B, (p2_1 - 1.0) / B },
                                { (p3_0 - 1.0) / B, (p3_1 - 0.0) / B }
                };
                SharedMatrix g = new SharedMatrix(gVals);
                double[][] wVals = {
                                { 1.0, -1.0 },
                                { -1.0, 1.0 },
                                { 0.5, 0.5 }
                };
                SharedMatrix w = new SharedMatrix(wVals);
                Activation activation = Activation.RELU;
                UnitRange body = Kernels.backprop(g, w, zPrev, aPrev, activation, gPrev);
                KernelTask task = new KernelTask(0, 2, 3, body);
                task.run();
                assertArrayEquals(roundVals(expectedGPrev), roundVals(gPrev.readRowMajor()));
        }

        @Test
        @Tag("backprop")
        void testBackprop_zeroGradientsOrWeights() {
        }

        @Test
        @Tag("backprop")
        void testBackprop_sigmoidBatch() {
                SharedMatrix gPrev = new SharedMatrix(4, 3);
                double[][] zPrevVals = {
                                { 0, 0, 0.5 },
                                { 0.5, 0.5, -0.5 },
                                { 0.5, -0.5, 1.5 },
                                { 1, 0, 0.5 } };
                double[][] aPrevVals = {
                                { 0.5, 0.5, 1.0 / (1.0 + StrictMath.exp(-0.5)) },
                                { 1.0 / (1.0 + StrictMath.exp(-0.5)), 1.0 / (1.0 + StrictMath.exp(-0.5)),
                                                1.0 / (1.0 + StrictMath.exp(0.5)) },
                                { 1.0 / (1.0 + StrictMath.exp(-0.5)), 1.0 / (1.0 + StrictMath.exp(0.5)),
                                                1.0 / (1.0 + StrictMath.exp(-1.5)) },
                                { 1.0 / (1.0 + StrictMath.exp(-1.0)), 0.5, 1.0 / (1.0 + StrictMath.exp(-0.5)) } };
                SharedMatrix aPrev = new SharedMatrix(aPrevVals);
                SharedMatrix zPrev = new SharedMatrix(zPrevVals);

                double B = 4.0;
                double[][] gVals = {
                                { (0.5 - 1.0) / B, (0.5 - 0.0) / B },
                                { (0.5 - 0.0) / B, (0.5 - 1.0) / B },
                                { (1.0 / (1.0 + StrictMath.exp(-1.0)) - 0.0) / B,
                                                ((1.0 - 1.0 / (1.0 + StrictMath.exp(-1.0))) - 1.0) / B },
                                { (1.0 / (1.0 + StrictMath.exp(-2.0)) - 1.0) / B,
                                                ((1.0 - 1.0 / (1.0 + StrictMath.exp(-2.0))) - 0.0) / B }
                };
                SharedMatrix g = new SharedMatrix(gVals);

                double[][] wVals = {
                                { 1.0, -1.0 },
                                { -1.0, 1.0 },
                                { 0.5, 0.5 }
                };
                SharedMatrix w = new SharedMatrix(wVals);

                double[][] expectedGPrev = {
                                { -0.25 * (0.5 * 0.5), 0.25 * (0.5 * 0.5), 0.0 },
                                { 0.25 * ((1.0 / (1.0 + StrictMath.exp(-0.5)))
                                                * (1.0 - 1.0 / (1.0 + StrictMath.exp(-0.5)))),
                                                -0.25 * ((1.0 / (1.0 + StrictMath.exp(-0.5)))
                                                                * (1.0 - 1.0 / (1.0 + StrictMath.exp(-0.5)))),
                                                0.0 },
                                { ((1.0 / (1.0 + StrictMath.exp(-1.0))) / 2.0)
                                                * ((1.0 / (1.0 + StrictMath.exp(-0.5)))
                                                                * (1.0 - 1.0 / (1.0 + StrictMath.exp(-0.5)))),
                                                -((1.0 / (1.0 + StrictMath.exp(-1.0))) / 2.0)
                                                                * ((1.0 / (1.0 + StrictMath.exp(0.5))) * (1.0
                                                                                - 1.0 / (1.0 + StrictMath.exp(0.5)))),
                                                0.0 },
                                { ((1.0 / (1.0 + StrictMath.exp(-2.0)) - 1.0) / 2.0)
                                                * ((1.0 / (1.0 + StrictMath.exp(-1.0)))
                                                                * (1.0 - 1.0 / (1.0 + StrictMath.exp(-1.0)))),
                                                -((1.0 / (1.0 + StrictMath.exp(-2.0)) - 1.0) / 2.0) * (0.5 * 0.5),
                                                0.0 }
                };

                Activation activation = Activation.SIGMOID;
                UnitRange body = Kernels.backprop(g, w, zPrev, aPrev, activation, gPrev);
                KernelTask task = new KernelTask(0, 0, 3, body);
                task.run();

                assertArrayEquals(roundVals(expectedGPrev), roundVals(gPrev.readRowMajor()));
        }

        @Test
        @Tag("backprop")
        void testBackprop_productOverflowPosInfThrowsE8() {
                SharedMatrix g = new SharedMatrix(new double[][] { { 1e200, 1.0 } });
                SharedMatrix w = new SharedMatrix(new double[][] { { 1e200, 1.0 } });
                SharedMatrix zPrev = new SharedMatrix(new double[][] { { 1.0 } });
                SharedMatrix aPrev = new SharedMatrix(new double[][] { { 1.0 } });
                SharedMatrix gPrev = new SharedMatrix(1, 1);

                UnitRange body = Kernels.backprop(g, w, zPrev, aPrev, Activation.RELU, gPrev);
                KernelTask task = new KernelTask(0, 0, 0, body);
                SynapseException ex = assertThrows(SynapseException.class, task::run);
                assertE8(ex, "backprop");
        }

        @Test
        @Tag("backprop")
        void testBackprop_sumOverflowThrowsE8() {
                // Each product is finite (1e308), but their sum overflows Double.MAX_VALUE
                SharedMatrix g = new SharedMatrix(new double[][] { { 1e308, 1e308 } });
                SharedMatrix w = new SharedMatrix(new double[][] { { 1.0, 1.0 } });
                SharedMatrix zPrev = new SharedMatrix(new double[][] { { 1.0 } });
                SharedMatrix aPrev = new SharedMatrix(new double[][] { { 1.0 } });
                SharedMatrix gPrev = new SharedMatrix(1, 1);

                UnitRange body = Kernels.backprop(g, w, zPrev, aPrev, Activation.RELU, gPrev);
                KernelTask task = new KernelTask(0, 0, 0, body);
                SynapseException ex = assertThrows(SynapseException.class, task::run);
                assertE8(ex, "backprop");
        }

        @Test
        @Tag("backprop")
        void testBackprop_infMinusInfNanThrowsE8() {
                // +Infinity from first product + (-Infinity) from second product = NaN
                SharedMatrix g = new SharedMatrix(new double[][] { { 1e200, -1e200 } });
                SharedMatrix w = new SharedMatrix(new double[][] { { 1e200, 1e200 } });
                SharedMatrix zPrev = new SharedMatrix(new double[][] { { 1.0 } });
                SharedMatrix aPrev = new SharedMatrix(new double[][] { { 1.0 } });
                SharedMatrix gPrev = new SharedMatrix(1, 1);

                UnitRange body = Kernels.backprop(g, w, zPrev, aPrev, Activation.RELU, gPrev);
                KernelTask task = new KernelTask(0, 0, 0, body);
                SynapseException ex = assertThrows(SynapseException.class, task::run);
                assertE8(ex, "backprop");
        }
}
