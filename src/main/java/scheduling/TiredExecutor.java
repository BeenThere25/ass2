package scheduling;

import java.util.List;

public class TiredExecutor {
    private final TiredThread[] workers;

    private final List<TiredThread> idle;

    private int pending;

    public TiredExecutor(int numThreads) {
        if (numThreads <= 0) {
            throw new IllegalArgumentException("Number of threads must be positive");
        }
        workers = new TiredThread[numThreads];
        idle = new java.util.ArrayList<TiredThread>(numThreads);
        for (int i = 0; i < numThreads; i++) {
            workers[i] = new TiredThread(i, 0.5 + Math.random(), this);
            idle.add(workers[i]);
        }
        pending = 0;
    }

    public void submitAll(List<Runnable> tasks) throws InterruptedException {
        for (Runnable task : tasks) {
            TiredThread freshestWorker = null;

            synchronized (this) {
                while (idle.isEmpty()) {
                    wait();
                }

                for (TiredThread worker : idle) {
                    if (freshestWorker == null || worker.getFatigue() < freshestWorker.getFatigue()) {
                        freshestWorker = worker;
                    }
                }

                idle.remove(freshestWorker);
                pending++;
            }
            freshestWorker.newTask(task);
        }
        synchronized (this) {
        while (pending > 0) {
            wait();
        }
    }
    }

    synchronized void taskCompleted(TiredThread worker, Throwable taskFailure) {
       if (worker != null && !idle.contains(worker)) {
        idle.add(worker);
    }
    if (pending > 0) {
        pending--;
    }
    notifyAll();
    }

    public void shutdown() throws InterruptedException {
        throw new UnsupportedOperationException("Not implemented");
    }

    public TiredThread[] getWorkers() {
        throw new UnsupportedOperationException("Not implemented");
    }
}
