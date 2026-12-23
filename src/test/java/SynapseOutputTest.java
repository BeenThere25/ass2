import org.junit.jupiter.api.Test;
import java.math.BigDecimal;
import java.math.RoundingMode;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.*;
//TODO DELETE THIS FILE
/**
 * JUnit 5 (Jupiter) & Java 8 compatible test suite for Synapse output files (JSON)
 * and scheduling logs (CSV), excluding training tests for now.
 *
 * Run with Maven:
 *   mvn test -Dtest=SynapseOutputTest
 */
public class SynapseOutputTest {

    private static final String EXPECTED_INFERENCE_JSON =
            "{\"output\":[[0.5,0.5],[0.5,0.5],[0.731059,0.268941],[0.880797,0.119203]],\"argmax\":[0,0,0,0]}";

    private static final String EXPECTED_ERROR_PATTERN =
            "^\\{\"error\":\\{\"code\":\"[^\"]+\",\"at\":\"[^\"]+\",\"message\":\"[^\"]*\"\\}\\}$";

    private static final String TASK_HEADER =
            "batch,epoch,step,kernel,target,task,worker,first,last,start_ns,end_ns";
    private static final String WORKER_HEADER =
            "worker,fatigue,time_used_ns,time_idle_ns";

    private static final Pattern PLAIN_NUMBER_PATTERN =
            Pattern.compile("^-?(0|[1-9]\\d*)(\\.\\d{1,6})?$");

    @Test
    public void testNumberFormatting() {
        assertEquals("0", formatNumber(0.0), "Zero formats as 0");
        assertEquals("0", formatNumber(-0.0), "Negative zero formats as 0");
        assertEquals("0", formatNumber(0.0000004), "Tiny positive rounding to zero");
        assertEquals("0", formatNumber(-0.0000004), "Tiny negative rounding to zero");
        assertEquals("0.000001", formatNumber(0.0000005), "HALF_UP boundary to 0.000001");
        assertEquals("-0.000001", formatNumber(-0.0000005), "Negative HALF_UP boundary to -0.000001");
        assertEquals("0.5", formatNumber(0.500000), "Strip trailing zeros");
        assertEquals("1", formatNumber(1.000000), "Strip trailing decimal point");
        assertEquals("-2", formatNumber(-2.000000), "Negative integer without decimal");
        assertEquals("0.731059", formatNumber(0.731058586), "Standard 6-decimal rounding");
        assertEquals("-0.119194", formatNumber(-0.1191942), "Negative 6-decimal rounding");
        assertEquals("0.000001", formatNumber(1e-6), "No scientific notation for 1e-6");
        assertEquals("10000000", formatNumber(1e7), "No scientific notation for 1e7");
    }

    @Test
    public void testInferenceJsonValidCases() {
        String specWithSpaces = "{\n  \"output\": [[0.5, 0.5], [0.5, 0.5], [0.731059, 0.268941], [0.880797, 0.119203]],\n  \"argmax\": [0, 0, 0, 0]\n}";
        assertEquals(EXPECTED_INFERENCE_JSON, stripWhitespace(specWithSpaces), "Spec inference JSON matches exactly");
        assertTrue(isValidInferenceJson(specWithSpaces));

        assertTrue(isValidInferenceJson("{\"output\":[[0.25,0.75]],\"argmax\":[1]}"), "Single row inference");
        assertTrue(isValidInferenceJson("{\"output\":[[0.333333,0.333333,0.333333]],\"argmax\":[0]}"), "Tie-breaking case");
    }

    @Test
    public void testInferenceJsonInvalidCases() {
        assertFalse(isValidInferenceJson("{\"argmax\":[0],\"output\":[[1]]}"), "Reject wrong key order");
        assertFalse(isValidInferenceJson("{\"output\":[[-0,1]],\"argmax\":[1]}"), "Reject -0 in output");
        assertFalse(isValidInferenceJson("{\"output\":[[1e-6,0.5]],\"argmax\":[1]}"), "Reject exponent notation");
        assertFalse(isValidInferenceJson("{\"output\":[[0.500000,0.5]],\"argmax\":[0]}"), "Reject trailing zeros");
        assertFalse(isValidInferenceJson("{\"output\":[[1.0,0.0]],\"argmax\":[0]}"), "Reject trailing .0");
    }

    @Test
    public void testErrorJsonValidAndInvalidCases() {
        assertTrue(isValidErrorJson("{\"error\": {\"code\": \"INVALID_INPUT\", \"at\": \"layers[0]\", \"message\": \"Dimension mismatch\"}}"));
        assertTrue(isValidErrorJson("{\"error\":{\"code\":\"MISSING_FIELD\",\"at\":\"root\",\"message\":\"Missing inputs\"}}"));
        assertTrue(isValidErrorJson("{\"error\":{\"code\":\"FILE_NOT_FOUND\",\"at\":\"cli\",\"message\":\"\"}}"));

        assertFalse(isValidErrorJson("{\"error\":{\"at\":\"root\",\"code\":\"X\",\"message\":\"m\"}}"), "Reject wrong error field order");
        assertFalse(isValidErrorJson("{\"error\":{\"code\":\"\",\"at\":\"root\",\"message\":\"m\"}}"), "Reject empty error code");
    }

    @Test
    public void testSchedulingLogValidCases() {
        String validInferenceLog =
                "batch,epoch,step,kernel,target,task,worker,first,last,start_ns,end_ns\n" +
                "1,0,0,LINEAR,layers[0],0,0,0,0,10482211,10484017\n" +
                "1,0,0,LINEAR,layers[0],1,1,1,1,10482650,10484112\n" +
                "1,0,0,LINEAR,layers[0],2,0,2,2,10484203,10485090\n" +
                "1,0,0,LINEAR,layers[0],3,1,3,3,10484301,10485176\n" +
                "2,0,0,ACTIVATE,layers[0],0,1,0,0,10533004,10533880\n" +
                "\n" +
                "worker,fatigue,time_used_ns,time_idle_ns\n" +
                "0,0.5,10000,2000\n" +
                "1,0.5,10200,1800\n" +
                "fairness,0.98\n";
        assertTrue(isValidLog(validInferenceLog, true, false), "Valid inference log from spec");

        String validErrorLog =
                "batch,epoch,step,kernel,target,task,worker,first,last,start_ns,end_ns\n" +
                "\n" +
                "worker,fatigue,time_used_ns,time_idle_ns\n" +
                "0,0,0,0\n" +
                "1,0,0,0\n" +
                "fairness,1\n";
        assertTrue(isValidLog(validErrorLog, false, true), "Valid validation-error log");

        String crlfLog =
                "batch,epoch,step,kernel,target,task,worker,first,last,start_ns,end_ns\r\n" +
                "1,0,0,LINEAR,layers[0],0,0,0,3,100,200\r\n" +
                "\r\n" +
                "worker,fatigue,time_used_ns,time_idle_ns\r\n" +
                "0,0,100,0\r\n" +
                "fairness,0\r\n";
        assertTrue(isValidLog(crlfLog, true, false), "Valid CRLF single-worker log");
    }

    @Test
    public void testSchedulingLogInvalidCases() {
        assertFalse(isValidLog(
                "batch,epoch,step,kernel,target,task,worker,first,last,start_ns,end_ns\n" +
                "1,0,0,LINEAR,layers[0],1,0,0,0,100,200\n" +
                "1,0,0,LINEAR,layers[0],0,0,0,0,100,200\n" +
                "\nworker,fatigue,time_used_ns,time_idle_ns\n0,0,100,0\nfairness,0\n", true, false),
                "Reject out-of-order tasks inside batch");

        assertFalse(isValidLog(
                "batch,epoch,step,kernel,target,task,worker,first,last,start_ns,end_ns\n" +
                "1,1,0,LINEAR,layers[0],0,0,0,0,100,200\n" +
                "\nworker,fatigue,time_used_ns,time_idle_ns\n0,0,100,0\nfairness,0\n", true, false),
                "Reject non-zero epoch in inference mode");

        assertFalse(isValidLog(
                "batch,epoch,step,kernel,target,task,worker,first,last,start_ns,end_ns\n" +
                "1,0,0,LINEAR,layers[0],0,0,0,0,200,100\n" +
                "\nworker,fatigue,time_used_ns,time_idle_ns\n0,0,100,0\nfairness,0\n", true, false),
                "Reject end_ns < start_ns");

        assertFalse(isValidLog(
                "batch,epoch,step,kernel,target,task,worker,first,last,start_ns,end_ns\n" +
                "1,0,0,LINEAR,layers[0],0,0,0,0,100,200\n" +
                "\nworker,fatigue,time_used_ns,time_idle_ns\n1,0,100,0\n0,0,100,0\nfairness,0\n", true, false),
                "Reject unsorted worker ids");

        assertFalse(isValidLog(
                "batch,epoch,step,kernel,target,task,worker,first,last,start_ns,end_ns\n" +
                "\nworker,fatigue,time_used_ns,time_idle_ns\n0,-0,0,0\nfairness,1\n", false, true),
                "Reject -0 fatigue");
    }

    // --- Helper methods ---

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
        return Pattern.matches(EXPECTED_ERROR_PATTERN, stripWhitespace(rawJson));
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
