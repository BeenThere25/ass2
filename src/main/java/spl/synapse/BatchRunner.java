package spl.synapse;

import java.util.ArrayList;
import java.util.List;

import parser.SchedulingLog;
import parser.SynapseException;
import scheduling.TiredExecutor;
import spl.synapse.kernel.KernelType;
import spl.synapse.kernel.Partitioner;
import spl.synapse.kernel.UnitRange;

public final class BatchRunner {
    private final TiredExecutor executor;
    private final int numThreads;
    private final SchedulingLog log;

    public BatchRunner(TiredExecutor executor, int numThreads, SchedulingLog log) {
        this.executor = executor;
        this.numThreads = numThreads;
        this.log = log;
    }

    public void setPosition(int epoch, int step) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public void run(KernelType kernel, String target, int units, UnitRange body)
            throws SynapseException, InterruptedException {
        List<Runnable> tasks = new ArrayList<>(
        Partitioner.split(units, numThreads, body));
        
        executor.submitAll(tasks);

    }
}
