package spl.synapse.kernel;

import scheduling.TimedTask;

public final class KernelTask implements TimedTask {
    private final int index;
    private final int first;
    private final int last;
    private final UnitRange body;

    private int workerId = -1;
    private long startNs;
    private long endNs;
    private boolean ran;

    public KernelTask(int index, int first, int last, UnitRange body) {
        this.index = index;
        this.first = first;
        this.last = last;
        this.body = body;
    }

    @Override
    public void run() {
        body.compute(first, last);
    }

    @Override
    public void recordExecution(int workerId, long startNs, long endNs) {
        this.workerId = workerId;
        this.startNs = startNs;
        this.endNs = endNs;
        this.ran = true;
    }

    public int getIndex() {
        return index;
    }

    public int getFirst() {
        return first;
    }

    public int getLast() {
        return last;
    }

    public int getWorkerId() {
        return workerId;
    }

    public long getStartNs() {
        return startNs;
    }

    public long getEndNs() {
        return endNs;
    }

    public boolean hasRun() {
        return ran;
    }
}
