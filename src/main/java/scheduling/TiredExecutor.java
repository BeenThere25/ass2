package scheduling;

import java.util.List;

public class TiredExecutor {
    private final TiredThread[] workers;

    private final List<TiredThread> idle;

    private int pending;

    public TiredExecutor(int numThreads) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public void submitAll(List<Runnable> tasks) throws InterruptedException {
        throw new UnsupportedOperationException("Not implemented");
    }

    synchronized void taskCompleted(TiredThread worker, Throwable taskFailure) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public void shutdown() throws InterruptedException {
        throw new UnsupportedOperationException("Not implemented");
    }

    public TiredThread[] getWorkers() {
        throw new UnsupportedOperationException("Not implemented");
    }
}
