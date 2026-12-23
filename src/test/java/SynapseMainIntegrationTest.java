import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Arrays;
import java.util.List;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.*;

//TODO DELETE THIS FILE

public class SynapseMainIntegrationTest {

    private static final String TASK_HEADER = "batch,epoch,step,kernel,target,task,worker,first,last,start_ns,end_ns";
    private static final String WORKER_HEADER = "worker,fatigue,time_used_ns,time_idle_ns";
    private static final Pattern PLAIN_NUMBER_PATTERN = Pattern.compile("^-?(0|[1-9]\\d*)(\\.\\d{1,6})?$");
    private static final Pattern ERROR_JSON_PATTERN = Pattern
        .compile("^\\{\"error\":\\{\"code\":\"[^\"]+\",\"at\":\"[^\"]*\",\"message\":\"[^\"]*\"\\}\\}$");

    @TempDir
    Path tempDir;

    @Test
    public void testEndToEndXorInferSpecExample() throws Exception {
        String inputJson = "{\n" +
                "  \"mode\": \"infer\",\n" +
                "  \"layers\": [\n" +
                "    {\n" +
                "      \"weights\": [[0.5, -0.5, 1.0], [0.5, 0.5, -1.0]],\n" +
                "      \"bias\": [[0, 0, 0.5]],\n" +
                "      \"activation\": \"relu\"\n" +
                "    },\n" +
                "    {\n" +
                "      \"weights\": [[1, -1], [-1, 1], [0.5, 0.5]],\n" +
                "      \"bias\": [[0, 0]],\n" +
                "      \"activation\": \"softmax\"\n" +
                "    }\n" +
                "  ],\n" +
                "  \"inputs\": [[0, 0], [0, 1], [1, 0], [1, 1]]\n" +
                "}";

        String expectedOutput = "{\"output\":[[0.5,0.5],[0.5,0.5],[0.731059,0.268941],[0.880797,0.119203]],\"argmax\":[0,0,0,0]}";

        RunResult res = runMain(inputJson, "2");
        printArtifacts("XOR Infer Spec Example (n=2)", res.outputJson, res.logCsv);

        assertEquals(0, res.exitCode, "Expected exit code 0 for valid inference. stderr:\n" + res.stderr);
        assertEquals(expectedOutput, stripWhitespace(res.outputJson),
                "Output JSON must match Section 8 spec after stripping whitespace");
        assertTrue(isValidLog(res.logCsv, true, false),
                "Scheduling log CSV must satisfy Section 8.1 rules");
    }

    @Test
    public void testEndToEndXorInferSingleThread() throws Exception {
        String inputJson = "{\n" +
                "  \"mode\": \"infer\",\n" +
                "  \"layers\": [\n" +
                "    {\n" +
                "      \"weights\": [[0.5, -0.5, 1.0], [0.5, 0.5, -1.0]],\n" +
                "      \"bias\": [[0, 0, 0.5]],\n" +
                "      \"activation\": \"relu\"\n" +
                "    },\n" +
                "    {\n" +
                "      \"weights\": [[1, -1], [-1, 1], [0.5, 0.5]],\n" +
                "      \"bias\": [[0, 0]],\n" +
                "      \"activation\": \"softmax\"\n" +
                "    }\n" +
                "  ],\n" +
                "  \"inputs\": [[0, 0], [0, 1], [1, 0], [1, 1]]\n" +
                "}";

        String expectedOutput = "{\"output\":[[0.5,0.5],[0.5,0.5],[0.731059,0.268941],[0.880797,0.119203]],\"argmax\":[0,0,0,0]}";

        RunResult res = runMain(inputJson, "1");
        printArtifacts("XOR Infer Single Thread (n=1)", res.outputJson, res.logCsv);

        assertEquals(0, res.exitCode, "Expected exit code 0 for valid inference. stderr:\n" + res.stderr);
        assertEquals(expectedOutput, stripWhitespace(res.outputJson));
        assertTrue(isValidLog(res.logCsv, true, false));
    }

    @Test
    public void testEndToEndValidationErrorShapeMismatch() throws Exception {
        String badInputJson = "{\n" +
                "  \"mode\": \"infer\",\n" +
                "  \"layers\": [\n" +
                "    {\n" +
                "      \"weights\": [[1, 0], [0, 1]],\n" +
                "      \"bias\": [[0, 0]],\n" +
                "      \"activation\": \"relu\"\n" +
                "    }\n" +
                "  ],\n" +
                "  \"inputs\": [[1, 2, 3]]\n" +
                "}";

        RunResult res = runMain(badInputJson, "2");
        printArtifacts("Validation Error (Shape Mismatch)", res.outputJson, res.logCsv);

        assertEquals(0, res.exitCode, "Expected exit code 0 even when error JSON is written. stderr:\n" + res.stderr);
        assertTrue(Pattern.matches(ERROR_JSON_PATTERN.pattern(), stripWhitespace(res.outputJson)),
                "Error output must match exact schema: error -> {code, at, message}");
        assertTrue(isValidLog(res.logCsv, false, true),
                "Validation failure log must contain no task lines");
    }

    @Test
    public void testEndToEndInvalidJsonError() throws Exception {
        RunResult res = runMain("{ invalid json", "2");
        printArtifacts("Malformed JSON Error", res.outputJson, res.logCsv);

        assertEquals(0, res.exitCode, "Expected exit code 0 even when error JSON is written. stderr:\n" + res.stderr);
        assertTrue(Pattern.matches(ERROR_JSON_PATTERN.pattern(), stripWhitespace(res.outputJson)),
                "Malformed JSON must produce an error JSON");
        assertTrue(isValidLog(res.logCsv, false, true),
                "Malformed JSON log must contain no task lines");
    }

    private RunResult runMain(String inputJsonContent, String numThreads) throws Exception {
        Path inputFile = tempDir.resolve("input.json");
        Path outputFile = tempDir.resolve("output.json");
        Path logFile = tempDir.resolve("log.csv");

        Files.write(inputFile, inputJsonContent.getBytes(StandardCharsets.UTF_8));

        String javaBin = Paths.get(System.getProperty("java.home"), "bin", "java").toString();
        String classpath = buildClasspath();

        List<String> command = Arrays.asList(
                javaBin,
                "-cp", classpath,
                "spl.synapse.Main",
                numThreads,
                inputFile.toString(),
                outputFile.toString(),
                logFile.toString()
        );

        ProcessBuilder pb = new ProcessBuilder(command);
        pb.directory(Paths.get("").toAbsolutePath().toFile());
        Process process = pb.start();

        byte[] stdoutBytes = readAllBytes(process.getInputStream());
        byte[] stderrBytes = readAllBytes(process.getErrorStream());
        int exitCode = process.waitFor();

        String stdout = new String(stdoutBytes, StandardCharsets.UTF_8);
        String stderr = new String(stderrBytes, StandardCharsets.UTF_8);
        if (!stdout.isEmpty()) {
            System.out.println(stdout);
        }

        String outputJson = readUtf8(outputFile);
        String logCsv = readUtf8(logFile);
        return new RunResult(exitCode, outputJson, logCsv, stderr);
    }

    private static String buildClasspath() {
        String classesDir = Paths.get("target", "classes").toAbsolutePath().toString();
        String testClassesDir = Paths.get("target", "test-classes").toAbsolutePath().toString();
        String sysCp = System.getProperty("java.class.path");
        if (sysCp == null || sysCp.isEmpty()) {
            return classesDir + File.pathSeparator + testClassesDir;
        }
        return classesDir + File.pathSeparator + testClassesDir + File.pathSeparator + sysCp;
    }

    private static byte[] readAllBytes(InputStream in) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        byte[] buf = new byte[4096];
        int n;
        while ((n = in.read(buf)) != -1) {
            out.write(buf, 0, n);
        }
        return out.toByteArray();
    }

    private static String readUtf8(Path path) throws IOException {
        assertTrue(Files.exists(path), "Expected generated file to exist: " + path);
        return new String(Files.readAllBytes(path), StandardCharsets.UTF_8);
    }

    private static void printArtifacts(String title, String outputJson, String logCsv) {
        System.out.println("\n========== " + title + " ==========");
        System.out.println("--- output.json ---");
        System.out.println(outputJson);
        System.out.println("--- log.csv ---");
        System.out.println(logCsv);
        System.out.println("===========================================");
    }

    private static String stripWhitespace(String s) {
        return s.replaceAll("\\s+", "");
    }

    private static boolean isValidLog(String rawCsv, boolean isInference, boolean isValidationError) {
        String normalized = rawCsv.replace("\r\n", "\n").replaceAll("\\s+$", "");
        String[] lines = normalized.split("\n", -1);
        if (lines.length < 4 || !TASK_HEADER.equals(lines[0])) {
            return false;
        }

        int blankIdx = -1;
        for (int i = 1; i < lines.length; i++) {
            if (lines[i].isEmpty()) {
                blankIdx = i;
                break;
            }
        }
        if (blankIdx == -1 || (isValidationError && blankIdx != 1)) {
            return false;
        }

        int prevBatch = 0;
        int prevTask = -1;
        for (int i = 1; i < blankIdx; i++) {
            String[] cols = lines[i].split(",", -1);
            if (cols.length != 11) {
                return false;
            }
            int batch = Integer.parseInt(cols[0]);
            int epoch = Integer.parseInt(cols[1]);
            int step = Integer.parseInt(cols[2]);
            int task = Integer.parseInt(cols[5]);
            long startNs = Long.parseLong(cols[9]);
            long endNs = Long.parseLong(cols[10]);

            if (batch < 1 || !(batch > prevBatch || (batch == prevBatch && task > prevTask))) {
                return false;
            }
            if (isInference && (epoch != 0 || step != 0)) {
                return false;
            }
            if (endNs < startNs) {
                return false;
            }
            prevBatch = batch;
            prevTask = task;
        }

        if (blankIdx + 1 >= lines.length || !WORKER_HEADER.equals(lines[blankIdx + 1])) {
            return false;
        }

        int fairnessIdx = lines.length - 1;
        int expectedWorkerId = 0;
        for (int i = blankIdx + 2; i < fairnessIdx; i++) {
            String[] cols = lines[i].split(",", -1);
            if (cols.length != 4) {
                return false;
            }
            if (Integer.parseInt(cols[0]) != expectedWorkerId) {
                return false;
            }
            if (!PLAIN_NUMBER_PATTERN.matcher(cols[1]).matches() || "-0".equals(cols[1])) {
                return false;
            }
            expectedWorkerId++;
        }

        String lastLine = lines[fairnessIdx];
        if (!lastLine.startsWith("fairness,")) {
            return false;
        }
        String score = lastLine.substring("fairness,".length());
        return PLAIN_NUMBER_PATTERN.matcher(score).matches() && !"-0".equals(score);
    }

    private static class RunResult {
        final int exitCode;
        final String outputJson;
        final String logCsv;
        final String stderr;

        RunResult(int exitCode, String outputJson, String logCsv, String stderr) {
            this.exitCode = exitCode;
            this.outputJson = outputJson;
            this.logCsv = logCsv;
            this.stderr = stderr;
        }
    }
}
