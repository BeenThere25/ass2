package parser;

import spl.synapse.kernel.KernelTask;
import spl.synapse.kernel.KernelType;
import scheduling.TiredThread;

import java.io.Closeable;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;

public final class SchedulingLog implements Closeable {
    static final String TASK_HEADER = "batch,epoch,step,kernel,target,task,worker,first,last,start_ns,end_ns";
    static final String WORKER_HEADER = "worker,fatigue,time_used_ns,time_idle_ns";

    public SchedulingLog(Path path) throws IOException {
        throw new UnsupportedOperationException("Not implemented");
    }

    public void tasks(int batch, int epoch, int step, KernelType kernel, String target, List<KernelTask> tasks) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public void workers(TiredThread[] workers) {
        throw new UnsupportedOperationException("Not implemented");
    }

    @Override
    public void close() throws IOException {
        throw new UnsupportedOperationException("Not implemented");
    }
}
