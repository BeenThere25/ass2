import org.junit.jupiter.api.Test;
import java.math.BigDecimal;
import java.math.RoundingMode;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.*;

//TODO DELETE THIS FILE

/**
 * Comprehensive 55-test JUnit 5 (Jupiter) & Java 8 compatible test suite for Synapse.
 * Covers:
 *   1. Number formatting (12 tests)
 *   2. Inference JSON valid cases (8 tests)
 *   3. Inference JSON invalid cases (10 tests)
 *   4. Error JSON valid & invalid cases (8 tests)
 *   5. Scheduling Log CSV valid cases (7 tests)
 *   6. Scheduling Log CSV invalid cases (10 tests)
 *
 * Training tests are intentionally excluded for now.
 * Run with Maven:
 *   mvn test -Dtest=SynapseComprehensiveTest
 */
public class SynapseComprehensiveTest {

    private static final String TASK_HEADER =
            "batch,epoch,step,kernel,target,task,worker,first,last,start_ns,end_ns";
    private static final String WORKER_HEADER =
            "worker,fatigue,time_used_ns,time_idle_ns";

    private static final Pattern PLAIN_NUMBER_PATTERN =
            Pattern.compile("^-?(0|[1-9]\\d*)(\\.\\d{1,6})?$");
    private static final Pattern ERROR_JSON_PATTERN =
            Pattern.compile("^\\{\"error\":\\{\"code\":\"[^\"]+\",\"at\":\"[^\"]+\",\"message\":\"[^\"]*\"\\}\\}$");

    // =========================================================
    // 1. Number Formatting Tests (12 tests)
    // =========================================================

    @Test public void test01_formatPositiveZero() { assertEquals("0", formatNumber(0.0)); }
    @Test public void test02_formatNegativeZero() { assertEquals("0", formatNumber(-0.0)); }
    @Test public void test03_formatTinyPositiveToZero() { assertEquals("0", formatNumber(0.0000004)); }
    @Test public void test04_formatTinyNegativeToZero() { assertEquals("0", formatNumber(-0.0000004)); }
    @Test public void test05_formatHalfUpPositiveBoundary() { assertEquals("0.000001", formatNumber(0.0000005)); }
    @Test public void test06_formatHalfUpNegativeBoundary() { assertEquals("-0.000001", formatNumber(-0.0000005)); }
    @Test public void test07_formatStripTrailingZeros() { assertEquals("0.5", formatNumber(0.500000)); }
    @Test public void test08_formatStripTrailingDecimalPoint() { assertEquals("1", formatNumber(1.000000)); }
    @Test public void test09_formatNegativeInteger() { assertEquals("-42", formatNumber(-42.000000)); }
    @Test public void test10_formatSpecValue() { assertEquals("0.731059", formatNumber(0.731058586)); }
    @Test public void test11_formatNoExponentSmall() { assertEquals("0.000001", formatNumber(1e-6)); }
    @Test public void test12_formatNoExponentLarge() { assertEquals("10000000", formatNumber(1e7)); }

    // =========================================================
    // 2. Inference JSON Valid Cases (8 tests)
    // =========================================================

    @Test
    public void test13_inferenceSpecExample() {
        String json = "{\n  \"output\": [[0.5, 0.5], [0.5, 0.5], [0.731059, 0.268941], [0.880797, 0.119203]],\n  \"argmax\": [0, 0, 0, 0]\n}";
        assertTrue(isValidInferenceJson(json));
    }

    @Test
    public void test14_inferenceSingleRow() {
        assertTrue(isValidInferenceJson("{\"output\":[[0.25,0.75]],\"argmax\":[1]}"));
    }

    @Test
    public void test15_inferenceSingleColumn() {
        assertTrue(isValidInferenceJson("{\"output\":[[0.9],[0.1]],\"argmax\":[0,0]}"));
    }

    @Test
    public void test16_inferenceTieArgmaxZero() {
        assertTrue(isValidInferenceJson("{\"output\":[[0.333333,0.333333,0.333333]],\"argmax\":[0]}"));
    }

    @Test
    public void test17_inferenceWithZeroAndOne() {
        assertTrue(isValidInferenceJson("{\"output\":[[0,1],[1,0]],\"argmax\":[1,0]}"));
    }

    @Test
    public void test18_inferenceWithNegativeValues() {
        assertTrue(isValidInferenceJson("{\"output\":[[-0.5,-0.25],[-1.5,0]],\"argmax\":[1,1]}"));
    }

    @Test
    public void test19_inferenceCompactNoWhitespace() {
        assertTrue(isValidInferenceJson("{\"output\":[[0.1,0.2,0.7]],\"argmax\":[2]}"));
    }

    @Test
    public void test20_inferenceExtraWhitespaceAndTabs() {
        assertTrue(isValidInferenceJson(" { \t \"output\" : [ [ 0.4 , 0.6 ] ] , \n \"argmax\" : [ 1 ] } "));
    }

    // =========================================================
    // 3. Inference JSON Invalid Cases (10 tests)
    // =========================================================

    @Test public void test21_rejectWrongKeyOrder() { assertFalse(isValidInferenceJson("{\"argmax\":[0],\"output\":[[1]]}")); }
    @Test public void test22_rejectNegativeZeroInOutput() { assertFalse(isValidInferenceJson("{\"output\":[[-0,1]],\"argmax\":[1]}")); }
    @Test public void test23_rejectNegativeZeroAtRowEnd() { assertFalse(isValidInferenceJson("{\"output\":[[1,-0]],\"argmax\":[0]}")); }
    @Test public void test24_rejectLowercaseExponent() { assertFalse(isValidInferenceJson("{\"output\":[[1e-6,0.5]],\"argmax\":[1]}")); }
    @Test public void test25_rejectUppercaseExponent() { assertFalse(isValidInferenceJson("{\"output\":[[1E-5,0.5]],\"argmax\":[1]}")); }
    @Test public void test26_rejectTrailingZeros() { assertFalse(isValidInferenceJson("{\"output\":[[0.500000,0.5]],\"argmax\":[0]}")); }
    @Test public void test27_rejectTrailingDotZero() { assertFalse(isValidInferenceJson("{\"output\":[[1.0,0.0]],\"argmax\":[0]}")); }
    @Test public void test28_rejectMissingArgmax() { assertFalse(isValidInferenceJson("{\"output\":[[0.5,0.5]]}")); }
    @Test public void test29_rejectMissingOutput() { assertFalse(isValidInferenceJson("{\"argmax\":[0]}")); }
    @Test public void test30_rejectEmptyJsonObject() { assertFalse(isValidInferenceJson("{}")); }

    // =========================================================
    // 4. Error JSON Valid & Invalid Cases (8 tests)
    // =========================================================

    @Test public void test31_errorValidE1MissingFile() { assertTrue(isValidErrorJson("{\"error\":{\"code\":\"E1\",\"at\":\"cli\",\"message\":\"File not found\"}}")); }
    @Test public void test32_errorValidE2InvalidJson() { assertTrue(isValidErrorJson("{\"error\": {\"code\": \"E2\", \"at\": \"root\", \"message\": \"Malformed JSON\"}}")); }
    @Test public void test33_errorValidE3DimensionMismatch() { assertTrue(isValidErrorJson("{\"error\":{\"code\":\"E3\",\"at\":\"layers[0]\",\"message\":\"Shape mismatch\"}}")); }
    @Test public void test34_errorValidEmptyMessage() { assertTrue(isValidErrorJson("{\"error\":{\"code\":\"E4\",\"at\":\"runtime\",\"message\":\"\"}}")); }
    @Test public void test35_errorRejectWrongFieldOrder() { assertFalse(isValidErrorJson("{\"error\":{\"at\":\"root\",\"code\":\"E1\",\"message\":\"m\"}}")); }
    @Test public void test36_errorRejectEmptyCode() { assertFalse(isValidErrorJson("{\"error\":{\"code\":\"\",\"at\":\"root\",\"message\":\"m\"}}")); }
    @Test public void test37_errorRejectEmptyAt() { assertFalse(isValidErrorJson("{\"error\":{\"code\":\"E1\",\"at\":\"\",\"message\":\"m\"}}")); }
    @Test public void test38_errorRejectMissingMessageField() { assertFalse(isValidErrorJson("{\"error\":{\"code\":\"E1\",\"at\":\"root\"}}")); }

    // =========================================================
    // 5. Scheduling Log CSV Valid Cases (7 tests)
    // =========================================================

    @Test
    public void test39_logSpecInferenceTwoWorkers() {
        String csv =
                TASK_HEADER + "\n" +
                "1,0,0,LINEAR,layers[0],0,0,0,0,10482211,10484017\n" +
                "1,0,0,LINEAR,layers[0],1,1,1,1,10482650,10484112\n" +
                "1,0,0,LINEAR,layers[0],2,0,2,2,10484203,10485090\n" +
                "1,0,0,LINEAR,layers[0],3,1,3,3,10484301,10485176\n" +
                "2,0,0,ACTIVATE,layers[0],0,1,0,0,10533004,10533880\n" +
                "\n" + WORKER_HEADER + "\n" +
                "0,0.5,10000,2000\n" +
                "1,0.5,10200,1800\n" +
                "fairness,0.98\n";
        printLog("test39_logSpecInferenceTwoWorkers", csv);
        assertTrue(isValidLog(csv, true, false));
    }

    @Test
    public void test40_logValidationErrorNoTasks() {
        String csv =
                TASK_HEADER + "\n\n" + WORKER_HEADER + "\n" +
                "0,0,0,0\n1,0,0,0\nfairness,1\n";
        printLog("test40_logValidationErrorNoTasks", csv);
        assertTrue(isValidLog(csv, false, true));
    }

    @Test
    public void test41_logSingleWorkerSingleTask() {
        String csv =
                TASK_HEADER + "\n" +
                "1,0,0,LINEAR,layers[0],0,0,0,3,100,200\n" +
                "\n" + WORKER_HEADER + "\n" +
                "0,0,100,0\nfairness,0\n";
        assertTrue(isValidLog(csv, true, false));
    }

    @Test
    public void test42_logCrlfLineEndings() {
        String csv =
                TASK_HEADER + "\r\n" +
                "1,0,0,LINEAR,layers[0],0,0,0,0,10,20\r\n" +
                "\r\n" + WORKER_HEADER + "\r\n" +
                "0,0.25,10,5\r\nfairness,0.5\r\n";
        assertTrue(isValidLog(csv, true, false));
    }

    @Test
    public void test43_logFourWorkersMultiLayer() {
        String csv =
                TASK_HEADER + "\n" +
                "1,0,0,LINEAR,layers[0],0,0,0,0,100,150\n" +
                "1,0,0,LINEAR,layers[0],1,1,1,1,100,155\n" +
                "1,0,0,LINEAR,layers[0],2,2,2,2,100,160\n" +
                "1,0,0,LINEAR,layers[0],3,3,3,3,100,165\n" +
                "2,0,0,ACTIVATE,layers[0],0,0,0,0,200,240\n" +
                "3,0,0,LINEAR,layers[1],0,2,0,0,300,350\n" +
                "\n" + WORKER_HEADER + "\n" +
                "0,0.1,90,10\n1,0.1,55,45\n2,0.2,110,5\n3,0.1,65,35\nfairness,0.91\n";
        printLog("test43_logFourWorkersMultiLayer", csv);
        assertTrue(isValidLog(csv, true, false));
    }

    @Test
    public void test44_logZeroDurationTaskAllowed() {
        String csv =
                TASK_HEADER + "\n" +
                "1,0,0,LINEAR,layers[0],0,0,0,0,500,500\n" +
                "\n" + WORKER_HEADER + "\n" +
                "0,0,0,500\nfairness,1\n";
        assertTrue(isValidLog(csv, true, false));
    }

    @Test
    public void test45_logNoTrailingNewlineAllowed() {
        String csv =
                TASK_HEADER + "\n" +
                "1,0,0,LINEAR,layers[0],0,0,0,0,10,20\n" +
                "\n" + WORKER_HEADER + "\n" +
                "0,0.5,10,0\nfairness,1";
        assertTrue(isValidLog(csv, true, false));
    }

    // =========================================================
    // 6. Scheduling Log CSV Invalid Cases (10 tests)
    // =========================================================

    @Test
    public void test46_logRejectBadTaskHeader() {
        String csv = "bad,header\n\n" + WORKER_HEADER + "\n0,0,0,0\nfairness,1\n";
        assertFalse(isValidLog(csv, true, false));
    }

    @Test
    public void test47_logRejectMissingBlankLine() {
        String csv = TASK_HEADER + "\n" + WORKER_HEADER + "\n0,0,0,0\nfairness,1\n";
        assertFalse(isValidLog(csv, false, true));
    }

    @Test
    public void test48_logRejectOutOfOrderBatches() {
        String csv =
                TASK_HEADER + "\n" +
                "2,0,0,LINEAR,layers[0],0,0,0,0,100,200\n" +
                "1,0,0,LINEAR,layers[0],0,0,0,0,100,200\n" +
                "\n" + WORKER_HEADER + "\n0,0,100,0\nfairness,1\n";
        assertFalse(isValidLog(csv, true, false));
    }

    @Test
    public void test49_logRejectOutOfOrderTasksInBatch() {
        String csv =
                TASK_HEADER + "\n" +
                "1,0,0,LINEAR,layers[0],1,0,0,0,100,200\n" +
                "1,0,0,LINEAR,layers[0],0,0,0,0,100,200\n" +
                "\n" + WORKER_HEADER + "\n0,0,100,0\nfairness,1\n";
        assertFalse(isValidLog(csv, true, false));
    }

    @Test
    public void test50_logRejectNonZeroEpochInInference() {
        String csv =
                TASK_HEADER + "\n" +
                "1,1,0,LINEAR,layers[0],0,0,0,0,100,200\n" +
                "\n" + WORKER_HEADER + "\n0,0,100,0\nfairness,1\n";
        assertFalse(isValidLog(csv, true, false));
    }

    @Test
    public void test51_logRejectNonZeroStepInInference() {
        String csv =
                TASK_HEADER + "\n" +
                "1,0,2,LINEAR,layers[0],0,0,0,0,100,200\n" +
                "\n" + WORKER_HEADER + "\n0,0,100,0\nfairness,1\n";
        assertFalse(isValidLog(csv, true, false));
    }

    @Test
    public void test52_logRejectEndBeforeStart() {
        String csv =
                TASK_HEADER + "\n" +
                "1,0,0,LINEAR,layers[0],0,0,0,0,500,499\n" +
                "\n" + WORKER_HEADER + "\n0,0,100,0\nfairness,1\n";
        assertFalse(isValidLog(csv, true, false));
    }

    @Test
    public void test53_logRejectUnsortedWorkerIds() {
        String csv =
                TASK_HEADER + "\n\n" + WORKER_HEADER + "\n" +
                "1,0,0,0\n0,0,0,0\nfairness,1\n";
        assertFalse(isValidLog(csv, false, true));
    }

    @Test
    public void test54_logRejectNegativeZeroFatigue() {
        String csv =
                TASK_HEADER + "\n\n" + WORKER_HEADER + "\n" +
                "0,-0,0,0\nfairness,1\n";
        assertFalse(isValidLog(csv, false, true));
    }

    @Test
    public void test55_logRejectTasksInValidationErrorLog() {
        String csv =
                TASK_HEADER + "\n" +
                "1,0,0,LINEAR,layers[0],0,0,0,0,100,200\n" +
                "\n" + WORKER_HEADER + "\n0,0,100,0\nfairness,1\n";
        assertFalse(isValidLog(csv, false, true));
    }

    // --- Helper methods ---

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
