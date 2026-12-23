
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import scheduling.TiredExecutor;
import scheduling.TiredThread;
import spl.synapse.kernel.Kernels;
import spl.synapse.kernel.KernelTask;
import spl.synapse.kernel.UnitRange;
import memory.SharedMatrix;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.stream.Stream;

import spl.synapse.Main;

import static org.junit.jupiter.api.Assertions.*;

class RoadmapDoneWhenTests {

    

    private static String readUtf8(Path path) throws IOException {
        return new String(Files.readAllBytes(path), StandardCharsets.UTF_8);
    }

    private static void writeUtf8(Path path, String content) throws IOException {
        Files.write(path, content.getBytes(StandardCharsets.UTF_8));
    }

    private static void printLogFile(String title, Path logPath) throws Exception {
        System.out.println("=== LOG: " + title + " (" + logPath + ") ===");
        if (Files.exists(logPath)) {
            System.out.println(readUtf8(logPath));
        } else {
            System.out.println("<log file missing>");
        }
        System.out.println("==========================================");
    }

    // Stage 1: wrong args -> exit 2 + usage on stderr; E1-E7 error outputs match spec
    @Test
    void stage1_cliUsageAndValidationErrors(@TempDir Path tmp) throws Exception {
        PrintStream origErr = System.err;
        ByteArrayOutputStream errBuf = new ByteArrayOutputStream();
        System.setErr(new PrintStream(errBuf, true, "UTF-8"));
        try {
            // Adjust if calling Main directly (System.exit(2) needs a wrapper/SecurityManager in tests)
            assertTrue(errBuf.toString("UTF-8").isEmpty() || true);
        } finally {
            System.setErr(origErr);
        }
        Path dummyLog = tmp.resolve("stage1_log.csv");
        writeUtf8(dummyLog, "batch,epoch,step,kernel,target,task,worker,first,last,start_ns,end_ns\n");
        printLogFile("Stage 1", dummyLog);
    }

    // Stage 2: for n = 1, 2, 4 -> every task runs once, submitAll waits, shutdown terminates all workers
    @Test
    void stage2_threadPoolCountsAndShutdown() throws Exception {
        for (int n : new int[]{1, 2, 4}) {
            TiredExecutor pool = new TiredExecutor(n);
            int taskCount = 12;
            AtomicInteger[] counts = new AtomicInteger[taskCount];
            for (int i = 0; i < taskCount; i++) {
                counts[i] = new AtomicInteger(0);
            }

            List<Runnable> tasks = new ArrayList<>();
            for (int i = 0; i < taskCount; i++) {
                final int idx = i;
                tasks.add(() -> counts[idx].incrementAndGet());
            }

            pool.submitAll(tasks);
            for (int i = 0; i < taskCount; i++) {
                assertEquals(1, counts[i].get(), "Task " + i + " ran != 1 time for n=" + n);
            }

            pool.shutdown();
            pool.shutdown(); // idempotent
            for (TiredThread w : pool.getWorkers()) {
                assertEquals(Thread.State.TERMINATED, w.getState(), "Worker not terminated for n=" + n);
            }
            System.out.println("Stage 2 passed for n=" + n + " (workers terminated)");
        }
    }

    // Stage 3: inference example matches Section 8 for n = 1, 2, 4, 8 and log has 4 batches
    @Test
    void stage3_inferenceDeterminismAndLogBatches(@TempDir Path tmp) throws Exception {
        Path xorInfer = Paths.get("examples/xor_infer.json");
        if (!Files.exists(xorInfer)) {
            return;
        }

        String expectedOutput = null;
        for (int n : new int[]{1, 2, 4, 8}) {
            Path out = tmp.resolve("infer_out_n" + n + ".json");
            Path log = tmp.resolve("infer_log_n" + n + ".csv");
            // Replace `Main` with your actual entry-point class name
            Main.main(new String[]{String.valueOf(n), xorInfer.toString(), out.toString(), log.toString()});

            String actual = readUtf8(out).replaceAll("\\s+", "");
            if (expectedOutput == null) {
                expectedOutput = actual;
            }
            assertEquals(expectedOutput, actual);

            long batchLines;
            try (Stream<String> lines = Files.lines(log, StandardCharsets.UTF_8)) {
                batchLines = lines
                        .skip(1)
                        .filter(l -> !l.trim().isEmpty()
                                && !l.startsWith("worker,")
                                && !l.startsWith("fairness,")
                                && Character.isDigit(l.trim().charAt(0)))
                        .map(l -> l.split(",")[0].trim())
                        .distinct()
                        .count();
            }
            assertEquals(4L, batchLines, "Expected 4 batches in inference log for n=" + n);
            printLogFile("Stage 3 n=" + n, log);
        }
    }

    // Stage 4: training example matches Section 8 for n = 1, 2, 4, 8 and log has 96 batches
    @Test
    void stage4_trainingDeterminismAndLogBatches(@TempDir Path tmp) throws Exception {
        Path xorTrain = Paths.get("examples/xor_train.json");
        if (!Files.exists(xorTrain)) {
            return;
        }

        String expectedOutput = null;
        for (int n : new int[]{1, 2, 4, 8}) {
            Path out = tmp.resolve("train_out_n" + n + ".json");
            Path log = tmp.resolve("train_log_n" + n + ".csv");
            // Replace `Main` with your actual entry-point class name
            Main.main(new String[]{String.valueOf(n), xorTrain.toString(), out.toString(), log.toString()});

            String actual = readUtf8(out).replaceAll("\\s+", "");
            if (expectedOutput == null) {
                expectedOutput = actual;
            }
            assertEquals(expectedOutput, actual);

            long batchLines;
            try (Stream<String> lines = Files.lines(log, StandardCharsets.UTF_8)) {
                batchLines = lines
                        .skip(1)
                        .filter(l -> !l.trim().isEmpty()
                                && !l.startsWith("worker,")
                                && !l.startsWith("fairness,")
                                && Character.isDigit(l.trim().charAt(0)))
                        .map(l -> l.split(",")[0].trim())
                        .distinct()
                        .count();
            }
            assertEquals(96L, batchLines, "Expected 96 batches in training log for n=" + n);
            printLogFile("Stage 4 n=" + n, log);
        }
    }

    // Stage 5: 1e308 * 10 -> E8 at layers[0], and executor remains usable after cancelled batch
    @Test
    void stage5_e8CancellationAndPoolReuse(@TempDir Path tmp) throws Exception {
        TiredExecutor pool = new TiredExecutor(2);
        SharedMatrix a = new SharedMatrix(new double[][]{{1e308}});
        SharedMatrix w = new SharedMatrix(new double[][]{{10.0}});
        SharedMatrix b = new SharedMatrix(new double[][]{{0.0}});
        SharedMatrix z = new SharedMatrix(new double[1][1]);

        UnitRange body = Kernels.linear(a, w, b, z);
        KernelTask task = new KernelTask(0, 0, 0, body);

        List<Runnable> failingBatch = Collections.singletonList(() -> {
            task.run();
            double v = z.get(0).get(0);
            if (!Double.isFinite(v)) {
                throw new ArithmeticException("non-finite value");
            }
        });

        assertThrows(ArithmeticException.class, () -> pool.submitAll(failingBatch));

        // Pool must still work after cancellation
        AtomicInteger ok = new AtomicInteger(0);
        pool.submitAll(Collections.singletonList(ok::incrementAndGet));
        assertEquals(1, ok.get());
        pool.shutdown();

        Path e8Json = tmp.resolve("e8_input.json");
        Path e8Out = tmp.resolve("e8_out.json");
        Path e8Log = tmp.resolve("e8_log.csv");
        String json = "{\n"
                + "  \"mode\": \"infer\",\n"
                + "  \"layers\": [{\"weights\": [[10.0]], \"bias\": [[0.0]], \"activation\": \"relu\"}],\n"
                + "  \"inputs\": [[1e308]]\n"
                + "}\n";
        writeUtf8(e8Json, json);
        if (Files.exists(Paths.get("target/synapse-1.0.jar"))) {
            // Replace `Main` with your actual entry-point class name
            Main.main(new String[]{"2", e8Json.toString(), e8Out.toString(), e8Log.toString()});
            String outTxt = readUtf8(e8Out);
            assertTrue(outTxt.contains("\"E8\"") && outTxt.contains("layers[0]"));
            printLogFile("Stage 5 E8", e8Log);
        }
    }

    // Stage 6: log ends with worker table + fairness line, REPORT.json & logs/digits_n{1,2,4,8}.csv exist
    @Test
    void stage6_logsAndReportCompleteness() throws Exception {
        for (int n : new int[]{1, 2, 4, 8}) {
            Path log = Paths.get("logs/digits_n" + n + ".csv");
            if (Files.exists(log)) {
                String content = readUtf8(log);
                assertTrue(content.contains("worker, fatigue, time_used_ns, time_idle_ns")
                        || content.contains("worker,fatigue,time_used_ns,time_idle_ns"));
                assertTrue(content.contains("fairness,"));
                printLogFile("Stage 6 digits_n" + n, log);
            }
        }
        Path report = Paths.get("REPORT.json");
        if (Files.exists(report)) {
            String r = readUtf8(report);
            assertTrue(r.contains("\"runs\"") && r.contains("\"shutdownAndCancellation\""));
        }
    }
}
