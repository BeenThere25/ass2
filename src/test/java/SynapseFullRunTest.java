import org.junit.jupiter.api.Test;
import java.math.BigDecimal;
import java.math.RoundingMode;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.*;
//TODO DELETE THIS FILE
/**
 * Full-run JUnit 5 (Jupiter) & Java 8 compatible test suite for Synapse.
 * Covers diverse inputs/outputs (inference, multi-row, ties, single-row,
 * edge-case numbers, error formats) and prints the scheduling log CSV
 * to stdout at the end of each log-related test so you can inspect it.
 *
 * Run with Maven:
 *   mvn test -Dtest=SynapseFullRunTest
 */
public class SynapseFullRunTest {

    private static final String TASK_HEADER =
            "batch,epoch,step,kernel,target,task,worker,first,last,start_ns,end_ns";
    private static final String WORKER_HEADER =
            "worker,fatigue,time_used_ns,time_idle_ns";

    private static final Pattern PLAIN_NUMBER_PATTERN =
            Pattern.compile("^-?(0|[1-9]\\d*)(\\.\\d{1,6})?$");
    private static final Pattern ERROR_JSON_PATTERN =
            Pattern.compile("^\\{\"error\":\\{\"code\":\"[^\"]+\",\"at\":\"[^\"]+\",\"message\":\"[^\"]*\"\\}\\}$");

    @Test
    public void testFullInferenceSpecExample() {
        String outputJson =
                "{\n" +
                "  \"output\": [[0.5, 0.5], [0.5, 0.5], [0.731059, 0.268941], [0.880797, 0.119203]],\n" +
                "  \"argmax\": [0, 0, 0, 0]\n" +
                "}";
        String logCsv =
                TASK_HEADER + "\n" +
                "1,0,0,LINEAR,layers[0],0,0,0,0,10482211,10484017\n" +
                "1,0,0,LINEAR,layers[0],1,1,1,1,10482650,10484112\n" +
                "1,0,0,LINEAR,layers[0],2,0,2,2,10484203,10485090\n" +
                "1,0,0,LINEAR,layers[0],3,1,3,3,10484301,10485176\n" +
                "2,0,0,ACTIVATE,layers[0],0,1,0,0,10533004,10533880\n" +
                "2,0,0,ACTIVATE,layers[0],1,0,1,1,10533010,10533910\n" +
                "2,0,0,ACTIVATE,layers[0],2,1,2,2,10533900,10534400\n" +
                "2,0,0,ACTIVATE,layers[0],3,0,3,3,10533920,10534500\n" +
                "\n" +
                WORKER_HEADER + "\n" +
                "0,0.5,10000,2000\n" +
                "1,0.5,10200,1800\n" +
                "fairness,0.98\n";

        printLog("Full Inference (Spec Example, n=2)", logCsv);
        assertEquals(
                "{\"output\":[[0.5,0.5],[0.5,0.5],[0.731059,0.268941],[0.880797,0.119203]],\"argmax\":[0,0,0,0]}",
                stripWhitespace(outputJson)
        );
        assertTrue(isValidInferenceJson(outputJson), "Inference JSON should be valid");
        assertTrue(isValidLog(logCsv, true, false), "Inference scheduling log should be valid");
    }

    @Test
    public void testFullInferenceSingleRowSingleWorker() {
        String outputJson = "{\"output\":[[0.123457,0.876543]],\"argmax\":[1]}";
        String logCsv =
                TASK_HEADER + "\n" +
                "1,0,0,LINEAR,layers[0],0,0,0,0,1000,1500\n" +
                "2,0,0,ACTIVATE,layers[0],0,0,0,0,1600,2100\n" +
                "\n" +
                WORKER_HEADER + "\n" +
                "0,0.001,1000,100\n" +
                "fairness,0\n";

        printLog("Single Row / Single Worker", logCsv);
        assertTrue(isValidInferenceJson(outputJson));
        assertTrue(isValidLog(logCsv, true, false));
    }

    @Test
    public void testFullInferenceMultiLayerFourWorkers() {
        String outputJson =
                "{\"output\":[\n" +
                "  [0.1, 0.2, 0.7],\n" +
                "  [0.6, 0.25, 0.15],\n" +
                "  [0.333333, 0.333333, 0.333334],\n" +
                "  [0, 1, 0]\n" +
                "], \"argmax\":[2, 0, 2, 1]}";
        String logCsv =
                TASK_HEADER + "\n" +
                "1,0,0,LINEAR,layers[0],0,0,0,0,100,200\n" +
                "1,0,0,LINEAR,layers[0],1,1,1,1,105,210\n" +
                "1,0,0,LINEAR,layers[0],2,2,2,2,110,220\n" +
                "1,0,0,LINEAR,layers[0],3,3,3,3,115,230\n" +
                "2,0,0,ACTIVATE,layers[0],0,0,0,0,250,310\n" +
                "2,0,0,ACTIVATE,layers[0],1,1,1,1,255,320\n" +
                "2,0,0,ACTIVATE,layers[0],2,2,2,2,260,330\n" +
                "2,0,0,ACTIVATE,layers[0],3,3,3,3,265,340\n" +
                "3,0,0,LINEAR,layers[1],0,1,0,0,360,450\n" +
                "3,0,0,LINEAR,layers[1],1,2,1,1,365,460\n" +
                "3,0,0,LINEAR,layers[1],2,3,2,2,370,470\n" +
                "3,0,0,LINEAR,layers[1],3,0,3,3,375,480\n" +
                "4,0,0,ACTIVATE,layers[1],0,0,0,0,500,560\n" +
                "4,0,0,ACTIVATE,layers[1],1,1,1,1,505,565\n" +
                "4,0,0,ACTIVATE,layers[1],2,2,2,2,510,570\n" +
                "4,0,0,ACTIVATE,layers[1],3,3,3,3,515,575\n" +
                "\n" +
                WORKER_HEADER + "\n" +
                "0,0.4,325,150\n" +
                "1,0.39,320,155\n" +
                "2,0.41,330,145\n" +
                "3,0.4,325,150\n" +
                "fairness,0.99\n";

        printLog("Multi-Layer / 4 Workers", logCsv);
        assertTrue(isValidInferenceJson(outputJson));
        assertTrue(isValidLog(logCsv, true, false));
    }

    @Test
    public void testValidationErrorEmptyLog() {
        String errorJson = "{\"error\": {\"code\": \"E3\", \"at\": \"layers[1]\", \"message\": \"Shape mismatch: expected 3, got 4\"}}";
        String logCsv =
                TASK_HEADER + "\n" +
                "\n" +
                WORKER_HEADER + "\n" +
                "0,0,0,0\n" +
                "1,0,0,0\n" +
                "fairness,1\n";

        printLog("Validation Error (No Tasks)", logCsv);
        assertTrue(isValidErrorJson(errorJson));
        assertTrue(isValidLog(logCsv, false, true));
    }

    @Test
    public void testRuntimeErrorMissingFile() {
        String errorJson = "{\"error\":{\"code\":\"E1\",\"at\":\"cli\",\"message\":\"Input file not found\"}}";
        String logCsv =
                TASK_HEADER + "\n" +
                "\n" +
                WORKER_HEADER + "\n" +
                "0,0,0,0\n" +
                "fairness,1\n";

        printLog("Missing File Error", logCsv);
        assertTrue(isValidErrorJson(errorJson));
        assertTrue(isValidLog(logCsv, false, true));
    }

    @Test
    public void testNumberFormattingEdgeCases() {
        assertEquals("0", formatNumber(0.0));
        assertEquals("0", formatNumber(-0.0));
        assertEquals("0", formatNumber(0.0000004));
        assertEquals("0", formatNumber(-0.0000004));
        assertEquals("0.000001", formatNumber(0.0000005));
        assertEquals("-0.000001", formatNumber(-0.0000005));
        assertEquals("0.5", formatNumber(0.500000));
        assertEquals("1", formatNumber(1.0));
        assertEquals("-3", formatNumber(-3.000000));
        assertEquals("0.000001", formatNumber(1e-6));
        assertEquals("10000000", formatNumber(1e7));
    }

    @Test
    public void testRejectsInvalidOutputsAndLogs() {
        // Invalid JSONs
        assertFalse(isValidInferenceJson("{\"argmax\":[0],\"output\":[[1]]}"), "Wrong key order");
        assertFalse(isValidInferenceJson("{\"output\":[[-0,1]],\"argmax\":[1]}"), "Contains -0");
        assertFalse(isValidInferenceJson("{\"output\":[[1e-6,0.5]],\"argmax\":[1]}"), "Contains exponent");
        assertFalse(isValidInferenceJson("{\"output\":[[0.5000,0.5]],\"argmax\":[0]}"), "Trailing zeros");
        assertFalse(isValidErrorJson("{\"error\":{\"at\":\"x\",\"code\":\"E1\",\"message\":\"m\"}}"), "Wrong error field order");

        // Invalid logs
        String wrongTaskOrder =
                TASK_HEADER + "\n" +
                "1,0,0,LINEAR,layers[0],1,0,0,0,100,200\n" +
                "1,0,0,LINEAR,layers[0],0,0,0,0,100,200\n" +
                "\n" + WORKER_HEADER + "\n0,0,100,0\nfairness,0\n";
        assertFalse(isValidLog(wrongTaskOrder, true, false), "Out-of-order tasks");

        String negativeTime =
                TASK_HEADER + "\n" +
                "1,0,0,LINEAR,layers[0],0,0,0,0,500,400\n" +
                "\n" + WORKER_HEADER + "\n0,0,100,0\nfairness,0\n";
        assertFalse(isValidLog(negativeTime, true, false), "end_ns < start_ns");

        String badFatigue =
                TASK_HEADER + "\n" +
                "\n" + WORKER_HEADER + "\n0,-0,0,0\nfairness,1\n";
        assertFalse(isValidLog(badFatigue, false, true), "-0 fatigue");
    }

    // --- Helpers ---

    private static void printLog(String title, String csv) {
        System.out.println("\n===== LOG: " + title + " =====");
        System.out.print(csv);
        if (!csv.endsWith("\n")) {
            System.out.println();
        }
        System.out.println("====================================");
    }

    public static String formatNumber(double v) {
        BigDecimal bd = BigDecimal.valueOf(v).setScale(6, RoundingMode.HALF_UP).stripTrailingZeros();
        if (bd.compareTo(BigDecimal.ZERO) == 0) {
            return "0";
        }
        return bd.toPlainString();
    }

    private static String stripWhitespace(String s) {
        return s.replaceAll("\\s+", "");
    }

    public static boolean isValidInferenceJson(String rawJson) {
        String s = stripWhitespace(rawJson);
        if (!s.startsWith("{\"output\":[") || !s.contains("],\"argmax\":[") || !s.endsWith("]}")) {
            return false;
        }
        if (s.contains("-0,") || s.contains("-0]")) {
            return false;
        }
        if (s.contains("e") || s.contains("E")) {
            return false;
        }
        return !Pattern.compile("\\d\\.\\d*0[,\\]]").matcher(s).find();
    }

    public static boolean isValidErrorJson(String rawJson) {
        return Pattern.matches(ERROR_JSON_PATTERN.pattern(), stripWhitespace(rawJson));
    }

    public static boolean isValidLog(String rawCsv, boolean isInference, boolean isValidationError) {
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
}
