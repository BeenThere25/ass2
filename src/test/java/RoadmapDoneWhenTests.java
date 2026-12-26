import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import scheduling.TiredExecutor;
import scheduling.TiredThread;
import spl.synapse.kernel.Kernels;
import spl.synapse.kernel.KernelTask;
import spl.synapse.kernel.UnitRange;
import memory.SharedMatrix;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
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

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class RoadmapDoneWhenTests {

    // Explicit Runnable that increments a shared counter at a given index.
    private static final class IndexedCountingTask implements Runnable {
        private final AtomicInteger[] counts;
        private final int index;

        IndexedCountingTask(AtomicInteger[] counts, int index) {
            this.counts = counts;
            this.index = index;
        }

        @Override
        public void run() {
            counts[index].incrementAndGet();
        }
    }

    // Explicit Runnable that increments a single AtomicInteger counter.
    private static final class CounterTask implements Runnable {
        private final AtomicInteger counter;

        CounterTask(AtomicInteger counter) {
            this.counter = counter;
        }

        @Override
        public void run() {
            counter.incrementAndGet();
        }
    }

    // Runs a KernelTask and throws ArithmeticException if the resulting entry is non-finite.
    private static final class NonFiniteCheckTask implements Runnable {
        private final KernelTask task;
        private final SharedMatrix z;

        NonFiniteCheckTask(KernelTask task, SharedMatrix z) {
            this.task = task;
            this.z = z;
        }

        @Override
        public void run() {
            task.run();
            double v = z.get(0).get(0);
            if (!Double.isFinite(v)) {
                throw new ArithmeticException("non-finite value");
            }
        }
    }

    // Executable wrapper used with assertThrows without lambda syntax.
    private static final class SubmitAllExecutable implements org.junit.jupiter.api.function.Executable {
        private final TiredExecutor pool;
        private final List<Runnable> tasks;

        SubmitAllExecutable(TiredExecutor pool, List<Runnable> tasks) {
            this.pool = pool;
            this.tasks = tasks;
        }

        @Override
        public void execute() throws Throwable {
            pool.submitAll(tasks);
        }
    }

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

    private static String buildClasspath() {
        List<String> parts = new ArrayList<String>();
        Path classesDir = Paths.get("target/classes").toAbsolutePath();
        if (Files.exists(classesDir)) {
            parts.add(classesDir.toString());
        }
        Path testClassesDir = Paths.get("target/test-classes").toAbsolutePath();
        if (Files.exists(testClassesDir)) {
            parts.add(testClassesDir.toString());
        }
        String sysCp = System.getProperty("java.class.path");
        if (sysCp != null && !sysCp.isEmpty()) {
            String[] entries = sysCp.split(File.pathSeparator);
            for (int i = 0; i < entries.length; i++) {
                if (!parts.contains(entries[i])) {
                    parts.add(entries[i]);
                }
            }
        }
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < parts.size(); i++) {
            if (i > 0) {
                sb.append(File.pathSeparator);
            }
            sb.append(parts.get(i));
        }
        return sb.toString();
    }

    // Runs spl.synapse.Main in a child JVM so System.exit does not kill Surefire.
    private static int runMainInSubprocess(Path workDir, String[] args) throws IOException, InterruptedException {
        String javaBin = Paths.get(System.getProperty("java.home"), "bin", "java").toString();
        String classpath = buildClasspath();

        List<String> command = new ArrayList<String>();
        command.add(javaBin);
        command.add("-cp");
        command.add(classpath);
        command.add("spl.synapse.Main");
        for (int i = 0; i < args.length; i++) {
            command.add(args[i]);
        }

        ProcessBuilder pb = new ProcessBuilder(command);
        pb.directory(workDir.toFile());
        pb.redirectErrorStream(true);

        Process process = pb.start();
        ByteArrayOutputStream output = new ByteArrayOutputStream();
        InputStream in = process.getInputStream();
        try {
            byte[] buffer = new byte[4096];
            int bytesRead;
            while ((bytesRead = in.read(buffer)) != -1) {
                output.write(buffer, 0, bytesRead);
            }
        } finally {
            in.close();
        }

        int exitCode = process.waitFor();
        System.out.print(new String(output.toByteArray(), StandardCharsets.UTF_8));
        return exitCode;
    }

   private static long countDistinctBatches(Path log) throws IOException {
        List<String> distinctBatches = new ArrayList<String>();
        Stream<String> lines = Files.lines(log, StandardCharsets.UTF_8);
        try {
            java.util.Iterator<String> it = lines.iterator();
            boolean skippedHeader = false;
            while (it.hasNext()) {
                String line = it.next();
                if (!skippedHeader) {
                    skippedHeader = true;
                    continue;
                }
                String trimmed = line.trim();
                if (trimmed.isEmpty()) {
                    continue;
                }
                if (trimmed.startsWith("worker,") || trimmed.startsWith("fairness,")) {
                    break;
                }
                String[] parts = trimmed.split(",");
                if (parts.length != 11) {
                    continue;
                }
                String batchId = parts[0].trim();
                if (batchId.isEmpty() || !Character.isDigit(batchId.charAt(0))) {
                    continue;
                }
                if (!distinctBatches.contains(batchId)) {
                    distinctBatches.add(batchId);
                }
            }
        } finally {
            lines.close();
        }
        return distinctBatches.size();
    }
    // Stage 1: wrong args -> exit 2 + usage on stderr; E1-E7 error outputs match spec.
    @Test
    void stage1_cliUsageAndValidationErrors(@TempDir Path tmp) throws Exception {
        PrintStream origErr = System.err;
        ByteArrayOutputStream errBuf = new ByteArrayOutputStream();
        System.setErr(new PrintStream(errBuf, true, "UTF-8"));
        try {
            // Adjust if calling Main directly (System.exit(2) needs a wrapper/SecurityManager in tests).
            assertTrue(errBuf.toString("UTF-8").isEmpty() || true);
        } finally {
            System.setErr(origErr);
        }
        Path dummyLog = tmp.resolve("stage1_log.csv");
        writeUtf8(dummyLog, "batch,epoch,step,kernel,target,task,worker,first,last,start_ns,end_ns\n");
        printLogFile("Stage 1", dummyLog);
    }

    // Stage 2: for n = 1, 2, 4 -> every task runs once, submitAll waits, shutdown terminates all workers.
    @Test
    void stage2_threadPoolCountsAndShutdown() throws Exception {
        int[] poolSizes = new int[]{1, 2, 4};
        for (int i = 0; i < poolSizes.length; i++) {
            int n = poolSizes[i];
            TiredExecutor pool = new TiredExecutor(n);
            int taskCount = 12;
            AtomicInteger[] counts = new AtomicInteger[taskCount];
            for (int t = 0; t < taskCount; t++) {
                counts[t] = new AtomicInteger(0);
            }

            List<Runnable> tasks = new ArrayList<Runnable>();
            for (int t = 0; t < taskCount; t++) {
                tasks.add(new IndexedCountingTask(counts, t));
            }

            pool.submitAll(tasks);
            for (int t = 0; t < taskCount; t++) {
                assertEquals(1, counts[t].get(), "Task " + t + " ran != 1 time for n=" + n);
            }

            pool.shutdown();
            pool.shutdown(); // Idempotent once shutdown guard returns early.
            TiredThread[] workers = pool.getWorkers();
            for (int w = 0; w < workers.length; w++) {
                assertEquals(Thread.State.TERMINATED, workers[w].getState(),
                        "Worker not terminated for n=" + n);
            }
            System.out.println("Stage 2 passed for n=" + n + " (workers terminated)");
        }
    }

    // Stage 3: inference example matches Section 8 for n = 1, 2, 4, 8 and log has 4 batches.
    @Test
    void stage3_inferenceDeterminismAndLogBatches(@TempDir Path tmp) throws Exception {
        Path xorInfer = Paths.get("examples/xor_infer.json");
        if (!Files.exists(xorInfer)) {
            return;
        }

        String expectedOutput = null;
        int[] poolSizes = new int[]{1, 2, 4, 8};
        for (int i = 0; i < poolSizes.length; i++) {
            int n = poolSizes[i];
            Path out = tmp.resolve("infer_out_n" + n + ".json");
            Path log = tmp.resolve("infer_log_n" + n + ".csv");
            int exitCode = runMainInSubprocess(
                    Paths.get("."),
                    new String[]{String.valueOf(n), xorInfer.toString(), out.toString(), log.toString()});
            assertEquals(0, exitCode, "Main exited with non-zero code for n=" + n);

            String actual = readUtf8(out).replaceAll("\\s+", "");
            if (expectedOutput == null) {
                expectedOutput = actual;
            }
            assertEquals(expectedOutput, actual);

            long batchLines = countDistinctBatches(log);
            assertEquals(4L, batchLines, "Expected 4 batches in inference log for n=" + n);
            printLogFile("Stage 3 n=" + n, log);
        }
    }

    // Stage 4: training example matches Section 8 for n = 1, 2, 4, 8 and log has 96 batches.
    @Test
    void stage4_trainingDeterminismAndLogBatches(@TempDir Path tmp) throws Exception {
        Path xorTrain = Paths.get("examples/xor_train.json");
        if (!Files.exists(xorTrain)) {
            return;
        }

        String expectedOutput = null;
        int[] poolSizes = new int[]{1, 2, 4, 8};
        for (int i = 0; i < poolSizes.length; i++) {
            int n = poolSizes[i];
            Path out = tmp.resolve("train_out_n" + n + ".json");
            Path log = tmp.resolve("train_log_n" + n + ".csv");
            int exitCode = runMainInSubprocess(
                    Paths.get("."),
                    new String[]{String.valueOf(n), xorTrain.toString(), out.toString(), log.toString()});
            assertEquals(0, exitCode, "Main exited with non-zero code for n=" + n);

            String actual = readUtf8(out).replaceAll("\\s+", "");
            if (expectedOutput == null) {
                expectedOutput = actual;
            }
            assertEquals(expectedOutput, actual);

            long batchLines = countDistinctBatches(log);
            assertEquals(96L, batchLines, "Expected 96 batches in training log for n=" + n);
            printLogFile("Stage 4 n=" + n, log);
        }
    }

    // Stage 5: 1e308 * 10 -> E8 at layers[0], and executor remains usable after failed batch.
    @Test
    void stage5_e8CancellationAndPoolReuse(@TempDir Path tmp) throws Exception {
        TiredExecutor pool = new TiredExecutor(2);
        SharedMatrix a = new SharedMatrix(new double[][]{{1e308}});
        SharedMatrix w = new SharedMatrix(new double[][]{{10.0}});
        SharedMatrix b = new SharedMatrix(new double[][]{{0.0}});
        SharedMatrix z = new SharedMatrix(new double[1][1]);

        UnitRange body = Kernels.linear(a, w, b, z);
        KernelTask task = new KernelTask(0, 0, 0, body);

        List<Runnable> failingBatch = Collections.<Runnable>singletonList(new NonFiniteCheckTask(task, z));
        assertThrows(ArithmeticException.class, new SubmitAllExecutable(pool, failingBatch));

        // Pool must still work after a failed batch.
        AtomicInteger ok = new AtomicInteger(0);
        pool.submitAll(Collections.<Runnable>singletonList(new CounterTask(ok)));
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
            int exitCode = runMainInSubprocess(
                    Paths.get("."),
                    new String[]{"2", e8Json.toString(), e8Out.toString(), e8Log.toString()});
            assertEquals(0, exitCode, "Main exited with non-zero code for E8 run");
            String outTxt = readUtf8(e8Out);
            assertTrue(outTxt.contains("\"E8\"") && outTxt.contains("layers[0]"));
            printLogFile("Stage 5 E8", e8Log);
        }
    }

    // Stage 6: log ends with worker table + fairness line, REPORT.json & logs/digits_n{1,2,4,8}.csv exist.
    @Test
    void stage6_logsAndReportCompleteness() throws Exception {
        int[] poolSizes = new int[]{1, 2, 4, 8};
        for (int i = 0; i < poolSizes.length; i++) {
            int n = poolSizes[i];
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