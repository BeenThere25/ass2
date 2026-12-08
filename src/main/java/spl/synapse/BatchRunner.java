package spl.synapse;

import parser.SchedulingLog;
import parser.SynapseException;
import scheduling.TiredExecutor;
import spl.synapse.kernel.KernelType;
import spl.synapse.kernel.UnitRange;

public final class BatchRunner {
    public BatchRunner(TiredExecutor executor, int numThreads, SchedulingLog log) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public void setPosition(int epoch, int step) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public void run(KernelType kernel, String target, int units, UnitRange body)
            throws SynapseException, InterruptedException {
        throw new UnsupportedOperationException("Not implemented");
    }
}
