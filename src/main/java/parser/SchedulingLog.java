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

public final class SchedulingLog implements Closeable {
    static final String TASK_HEADER = "batch,epoch,step,kernel,target,task,worker,first,last,start_ns,end_ns";
    static final String WORKER_HEADER = "worker,fatigue,time_used_ns,time_idle_ns";

// Opens the log file and writes the task CSV header
    public SchedulingLog(Path path) throws IOException {
        throw new UnsupportedOperationException("Not implemented");
    }

    // Appends completed tasks for a batch ordered by task index
    public void tasks(int batch, int epoch, int step, KernelType kernel, String target, List<KernelTask> tasks) {
        throw new UnsupportedOperationException("Not implemented");
    }

    // Buffers the worker table and fairness score for close()
    public void workers(TiredThread[] workers) {
        throw new UnsupportedOperationException("Not implemented");
    }

    // Writes the buffered worker summary and closes the log file
    @Override
    public void close() throws IOException {
        throw new UnsupportedOperationException("Not implemented");
    }
}
