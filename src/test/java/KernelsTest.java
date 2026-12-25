import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.math.BigDecimal;
import java.math.RoundingMode;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

import memory.SharedMatrix;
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
        void testLoss_diffFromMaxOverflowThrowsArithmeticException() {
                // m = 1e308, z[0] = -1e308 -> m - z[0] = 2e308 -> +Infinity
                SharedMatrix losses = new SharedMatrix(1, 1);
                int[] labels = { 0 };
                SharedMatrix z = new SharedMatrix(new double[][] { { -1e308, 1e308 } });

                KernelTask task = new KernelTask(0, 0, 0, Kernels.loss(z, labels, 0, losses));
                assertThrows(ArithmeticException.class, task::run);
        }

        @Tag("loss")
        @Test
        void testLoss_largeNegativeTargetOverflowThrowsArithmeticException() {
                SharedMatrix losses = new SharedMatrix(1, 1);
                int[] labels = { 0 };
                SharedMatrix z = new SharedMatrix(new double[][] { { -Double.MAX_VALUE, 0.0, Double.MAX_VALUE } });

                KernelTask task = new KernelTask(0, 0, 0, Kernels.loss(z, labels, 0, losses));
                assertThrows(ArithmeticException.class, task::run);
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

        // --- bgradpartial ---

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
                SharedMatrix g = new SharedMatrix(new double[][] { { 4.25 } });
                SharedMatrix blocks = new SharedMatrix(1, 1);

                UnitRange body = Kernels.bgradPartial(g, blocks);
                new KernelTask(0, 0, 0, body).run();

                assertArrayEquals(roundVals(new double[][] { { 4.25 } }), roundVals(blocks.readRowMajor()));
        }

        @Test
        @Tag("bgradpartial")
        void testBgradPartial_subRangeExecution() {
                int numRows = BLOCK_SIZE * 3;
                int numCols = 2;
                double[][] gVals = new double[numRows][numCols];
                for (int r = 0; r < numRows; r++) {
                        gVals[r][0] = 1.0;
                        gVals[r][1] = 2.0;
                }
                SharedMatrix g = new SharedMatrix(gVals);
                SharedMatrix blocks = new SharedMatrix(3, numCols);

                // Run only block 1 (middle block); blocks 0 and 2 must remain 0
                UnitRange body = Kernels.bgradPartial(g, blocks);
                new KernelTask(0, 1, 1, body).run();

                double[][] expected = {
                                { 0.0, 0.0 },
                                { BLOCK_SIZE * 1.0, BLOCK_SIZE * 2.0 },
                                { 0.0, 0.0 }
                };
                assertArrayEquals(roundVals(expected), roundVals(blocks.readRowMajor()));
        }

        @Test
        @Tag("bgradpartial")
        void testBgradPartial_multipleWorkersOrDisjointRanges() {
                int numRows = BLOCK_SIZE * 2 + 5;
                int numCols = 2;
                int blocksNum = (numRows + BLOCK_SIZE - 1) / BLOCK_SIZE; // 3
                double[][] gVals = new double[numRows][numCols];
                for (int r = 0; r < numRows; r++) {
                        gVals[r][0] = r + 1.0;
                        gVals[r][1] = -(r + 1.0);
                }
                SharedMatrix g = new SharedMatrix(gVals);
                SharedMatrix blocks = new SharedMatrix(blocksNum, numCols);

                UnitRange body = Kernels.bgradPartial(g, blocks);
                new KernelTask(0, 0, 0, body).run();
                new KernelTask(1, 1, 1, body).run();
                new KernelTask(2, 2, 2, body).run();

                double[][] expected = new double[blocksNum][numCols];
                for (int b = 0; b < blocksNum; b++) {
                        int start = b * BLOCK_SIZE;
                        int end = Math.min(start + BLOCK_SIZE, numRows);
                        for (int r = start; r < end; r++) {
                                expected[b][0] += gVals[r][0];
                                expected[b][1] += gVals[r][1];
                        }
                }
                assertArrayEquals(roundVals(expected), roundVals(blocks.readRowMajor()));
        }

        @Test
        @Tag("bgradpartial")
        void testBgradPartial_zeroGradients() {
                double[][] gVals = {
                                { 0.0, 0.0, 0.0 },
                                { 0.0, 0.0, 0.0 },
                                { 0.0, 0.0, 0.0 }
                };
                SharedMatrix g = new SharedMatrix(gVals);
                SharedMatrix blocks = new SharedMatrix(1, 3);

                new KernelTask(0, 0, 0, Kernels.bgradPartial(g, blocks)).run();

                assertArrayEquals(roundVals(new double[][] { { 0.0, 0.0, 0.0 } }), roundVals(blocks.readRowMajor()));
        }

        @Test
        @Tag("bgradpartial")
        void testBgradPartial_negativeAndMixedGradients() {
                double[][] gVals = {
                                { -1.5, 2.0 },
                                { 3.5, -5.0 },
                                { -2.0, 1.0 },
                                { 0.5, 2.0 }
                };
                SharedMatrix g = new SharedMatrix(gVals);
                SharedMatrix blocks = new SharedMatrix(1, 2);

                new KernelTask(0, 0, 0, Kernels.bgradPartial(g, blocks)).run();

                double[][] expected = { { 0.5, 0.0 } };
                assertArrayEquals(roundVals(expected), roundVals(blocks.readRowMajor()));
        }

        @Test
        @Tag("bgradpartial")
        void testBgradPartial_positiveOverflowSumThrowsArithmeticException() {
                // Both inputs are finite; their sum overflows Double.MAX_VALUE -> +Infinity
                SharedMatrix g = new SharedMatrix(new double[][] {
                                { 1e308, 0.0 },
                                { 1e308, 0.0 }
                });
                SharedMatrix blocks = new SharedMatrix(1, 2);

                KernelTask task = new KernelTask(0, 0, 0, Kernels.bgradPartial(g, blocks));
                assertThrows(ArithmeticException.class, task::run);
        }

        @Test
        @Tag("bgradpartial")
        void testBgradPartial_negativeOverflowSumThrowsArithmeticException() {
                // Both inputs are finite; their sum overflows -Double.MAX_VALUE -> -Infinity
                SharedMatrix g = new SharedMatrix(new double[][] {
                                { -1e308, 0.0 },
                                { -1e308, 0.0 }
                });
                SharedMatrix blocks = new SharedMatrix(1, 2);

                KernelTask task = new KernelTask(0, 0, 0, Kernels.bgradPartial(g, blocks));
                assertThrows(ArithmeticException.class, task::run);
        }

        @Test
        @Tag("bgradpartial")
        void testBgradPartial_cancellationAfterOverflowThrowsArithmeticException() {
                // All inputs are finite: first two rows overflow to +Infinity, next two push toward -Infinity (NaN if accumulated)
                SharedMatrix g = new SharedMatrix(new double[][] {
                                { 1e308, 0.0 },
                                { 1e308, 0.0 },
                                { -1e308, 0.0 },
                                { -1e308, 0.0 }
                });
                SharedMatrix blocks = new SharedMatrix(1, 2);

                KernelTask task = new KernelTask(0, 0, 0, Kernels.bgradPartial(g, blocks));
                assertThrows(ArithmeticException.class, task::run);
        }

        @Test
        @Tag("bgradpartial")
        void testBgradPartial_invalidRowRangeOutOfBounds() {
                SharedMatrix g = new SharedMatrix(new double[][] { { 1.0, 2.0 } });
                SharedMatrix blocks = new SharedMatrix(1, 2);

                KernelTask task = new KernelTask(0, 0, 1, Kernels.bgradPartial(g, blocks));
                assertThrows(IndexOutOfBoundsException.class, task::run);
        }

        // --- backprop ---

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
                double p2_0 = 1.0 / (1.0 + StrictMath.exp(-1.0));
                double p2_1 = 1.0 - p2_0;
                double p3_0 = 1.0 / (1.0 + StrictMath.exp(-2.0));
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
                double p2_0 = 1.0 / (1.0 + StrictMath.exp(-1.0));
                double p2_1 = 1.0 - p2_0;
                double p3_0 = 1.0 / (1.0 + StrictMath.exp(-2.0));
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
                SharedMatrix g = new SharedMatrix(new double[][] {
                                { 0.0, 0.0 },
                                { 0.0, 0.0 }
                });
                SharedMatrix w = new SharedMatrix(new double[][] {
                                { 1.0, -2.0 },
                                { 3.0, 0.5 }
                });
                SharedMatrix zPrev = new SharedMatrix(new double[][] {
                                { 1.0, 2.0 },
                                { 0.5, -1.0 }
                });
                SharedMatrix aPrev = new SharedMatrix(new double[][] {
                                { 1.0, 2.0 },
                                { 0.5, 0.0 }
                });
                SharedMatrix gPrev = new SharedMatrix(2, 2);

                new KernelTask(0, 0, 1, Kernels.backprop(g, w, zPrev, aPrev, Activation.RELU, gPrev)).run();
                assertArrayEquals(roundVals(new double[][] { { 0.0, 0.0 }, { 0.0, 0.0 } }),
                                roundVals(gPrev.readRowMajor()));

                // Non-zero gradients with zero weights should also produce zeros
                SharedMatrix gNonZero = new SharedMatrix(new double[][] {
                                { 1.5, -2.5 },
                                { 0.3, 0.7 }
                });
                SharedMatrix wZero = new SharedMatrix(new double[][] {
                                { 0.0, 0.0 },
                                { 0.0, 0.0 }
                });
                new KernelTask(1, 0, 1, Kernels.backprop(gNonZero, wZero, zPrev, aPrev, Activation.RELU, gPrev)).run();
                assertArrayEquals(roundVals(new double[][] { { 0.0, 0.0 }, { 0.0, 0.0 } }),
                                roundVals(gPrev.readRowMajor()));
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
        void testBackprop_productOverflowPosInfThrowsArithmeticException() {
                SharedMatrix g = new SharedMatrix(new double[][] { { 1e200, 1.0 } });
                SharedMatrix w = new SharedMatrix(new double[][] { { 1e200, 1.0 } });
                SharedMatrix zPrev = new SharedMatrix(new double[][] { { 1.0 } });
                SharedMatrix aPrev = new SharedMatrix(new double[][] { { 1.0 } });
                SharedMatrix gPrev = new SharedMatrix(1, 1);

                UnitRange body = Kernels.backprop(g, w, zPrev, aPrev, Activation.RELU, gPrev);
                KernelTask task = new KernelTask(0, 0, 0, body);
                assertThrows(ArithmeticException.class, task::run);
        }

        @Test
        @Tag("backprop")
        void testBackprop_sumOverflowThrowsArithmeticException() {
                SharedMatrix g = new SharedMatrix(new double[][] { { 1e308, 1e308 } });
                SharedMatrix w = new SharedMatrix(new double[][] { { 1.0, 1.0 } });
                SharedMatrix zPrev = new SharedMatrix(new double[][] { { 1.0 } });
                SharedMatrix aPrev = new SharedMatrix(new double[][] { { 1.0 } });
                SharedMatrix gPrev = new SharedMatrix(1, 1);

                UnitRange body = Kernels.backprop(g, w, zPrev, aPrev, Activation.RELU, gPrev);
                KernelTask task = new KernelTask(0, 0, 0, body);
                assertThrows(ArithmeticException.class, task::run);
        }

        @Test
        @Tag("backprop")
        void testBackprop_infMinusInfNanThrowsArithmeticException() {
                SharedMatrix g = new SharedMatrix(new double[][] { { 1e200, -1e200 } });
                SharedMatrix w = new SharedMatrix(new double[][] { { 1e200, 1e200 } });
                SharedMatrix zPrev = new SharedMatrix(new double[][] { { 1.0 } });
                SharedMatrix aPrev = new SharedMatrix(new double[][] { { 1.0 } });
                SharedMatrix gPrev = new SharedMatrix(1, 1);

                UnitRange body = Kernels.backprop(g, w, zPrev, aPrev, Activation.RELU, gPrev);
                KernelTask task = new KernelTask(0, 0, 0, body);
                assertThrows(ArithmeticException.class, task::run);
        }
}
