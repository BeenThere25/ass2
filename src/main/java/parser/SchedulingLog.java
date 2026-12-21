package parser;

import spl.synapse.kernel.KernelTask;
import spl.synapse.kernel.KernelType;
import scheduling.TiredThread;

// Allows use in try-with-resources blocks
import java.io.Closeable;
// Checked exception for file I/O failures
import java.io.IOException;
// Filesystem path abstraction for the log file
import java.nio.file.Path;
import java.util.List;

// --- Added imports ---
// Buffered character stream for writing CSV output efficiently
import java.io.BufferedWriter;
// Exact decimal rounding and formatting for fairness and fatigue metrics
import java.math.BigDecimal;
import java.math.RoundingMode;
// UTF-8 encoding constant for opening the log file
import java.nio.charset.StandardCharsets;
// Directory creation and buffered writer factory methods
import java.nio.file.Files;
// Resizable lists, sorting comparators, and null checks
import java.util.ArrayList;
import java.util.Comparator;
import java.util.Objects;

public final class SchedulingLog implements Closeable {
    static final String TASK_HEADER = "batch,epoch,step,kernel,target,task,worker,first,last,start_ns,end_ns";
    static final String WORKER_HEADER = "worker,fatigue,time_used_ns,time_idle_ns";

    // Buffered UTF-8 writer for the output CSV file
    private final BufferedWriter writer;
    // Pre-formatted worker rows ordered by worker ID, flushed in close()
    private final List<String> workerRows = new ArrayList<>();
    // Formatted sum of squared fatigue deviations, or null if workers() was never
    // called
    private String formattedFairness = null;
    // Guards against writing after close() and makes close() idempotent
    private boolean closed = false;

    // Opens the log file and writes the task CSV header
    public SchedulingLog(Path path) throws IOException {
        Objects.requireNonNull(path, "path");

        // Ensure parent folders exist before opening the writer
        Path parent = path.getParent();
        if (parent != null) {
            Files.createDirectories(parent);
        }

        this.writer = Files.newBufferedWriter(path, StandardCharsets.UTF_8);
        writer.write(TASK_HEADER);
        writer.newLine();
    }

    // Appends completed tasks for a batch ordered by task index

    public void tasks(int batch, int epoch, int step, KernelType kernel, String target, List<KernelTask> tasks) {
        if (closed || tasks == null || tasks.isEmpty()) {
            return;
        }

        // Copy before sorting so the caller's list order is not mutated
        List<KernelTask> sorted = new ArrayList<>(tasks);
        sorted.sort(Comparator.comparingInt(KernelTask::getIndex));

        // Escape shared batch metadata once outside the task loop
        String escapedTarget = csvEscape(target);
        String kernelName = kernel == null ? "" : kernel.name();

        try {
            for (KernelTask t : sorted) {
                // Skip tasks that were cancelled or never executed
                if (!t.hasRun()) {
                    continue;
                }
                writer.write(batch + ","
                        + epoch + ","
                        + step + ","
                        + csvEscape(kernelName) + ","
                        + escapedTarget + ","
                        + t.getIndex() + ","
                        + t.getWorkerId() + ","
                        + t.getFirst() + ","
                        + t.getLast() + ","
                        + t.getStartNs() + ","
                        + t.getEndNs());
                writer.newLine();
            }
        } catch (IOException e) {
            // Wrap checked I/O failure because tasks() does not declare throws IOException
            throw new RuntimeException("Failed writing task rows to scheduling log", e);
        }
    }

    // Buffers the worker table and fairness score for close()
    public void workers(TiredThread[] workers) {
        if (closed || workers == null) {
            return;
        }

        // Drop null slots and order workers deterministically by ID
        List<TiredThread> sorted = new ArrayList<>();
        for (TiredThread w : workers) {
            if (w != null) {
                sorted.add(w);
            }
        }
        sorted.sort(Comparator.comparingInt(TiredThread::getWorkerId));

        workerRows.clear();
        if (sorted.isEmpty()) {
            formattedFairness = "0";
            return;
        }

        // First pass: collect fatigue values and compute the arithmetic mean
        double[] fatigues = new double[sorted.size()];
        double sum = 0.0;
        for (int i = 0; i < sorted.size(); i++) {
            fatigues[i] = sorted.get(i).getFatigue();
            sum += fatigues[i];
        }
        double mean = sum / sorted.size();

        // Second pass: format worker rows and accumulate sum of squared deviations from
        // the mean
        double sumSqDiff = 0.0;
        for (int i = 0; i < sorted.size(); i++) {
            TiredThread w = sorted.get(i);
            double diff = fatigues[i] - mean;
            sumSqDiff += diff * diff;

            // Matches TiredThread's getTimeUsed() and getTimeIdle() accessors
            workerRows.add(w.getWorkerId() + ","
                    + formatNumber(fatigues[i]) + ","
                    + w.getTimeUsed() + ","
                    + w.getTimeIdle());
        }

        formattedFairness = formatNumber(sumSqDiff);
    }

    // Writes the buffered worker summary and closes the log file
    @Override
    public void close() throws IOException {
        if (closed) {
            return;
        }
        closed = true;

        // try-with-resources flushes and closes the underlying BufferedWriter
        try (BufferedWriter w = this.writer) {
            // Blank line separates the task section from the worker section
            w.newLine();
            w.write(WORKER_HEADER);
            w.newLine();
            for (String row : workerRows) {
                w.write(row);
                w.newLine();
            }
            if (formattedFairness != null) {
                w.write("fairness," + formattedFairness);
                w.newLine();
            }
            w.flush();
        }
    }

    // Formats floating-point metrics with half-up scale 6, no exponent, no trailing
    // zeros, and never "-0"
    //by the needed format that is used in the report and the csv file

    static String formatNumber(double value) {
        if (!Double.isFinite(value)) {
            return "0";
        }

        BigDecimal scaled = BigDecimal.valueOf(value)
                .setScale(6, RoundingMode.HALF_UP);

        // Guard against "-0" or "0.000000" after stripping trailing zeros
        if (scaled.compareTo(BigDecimal.ZERO) == 0) {
            return "0";
        }

        return scaled.stripTrailingZeros().toPlainString();
    }

    //just a chack can be removed after tests
    // Quotes CSV fields containing commas, quotes, or line breaks using RFC-4180
    // doubling
    private static String csvEscape(String value) {
        if (value == null) {
            return "";
        }
        boolean needsQuotes = value.indexOf(',') >= 0
                || value.indexOf('"') >= 0
                || value.indexOf('\n') >= 0
                || value.indexOf('\r') >= 0;
        if (!needsQuotes) {
            return value;
        }
        return '"' + value.replace("\"", "\"\"") + '"';
    }
}
