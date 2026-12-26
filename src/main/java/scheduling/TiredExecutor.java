package scheduling;

import java.util.List;

import parser.SynapseException;

public class TiredExecutor {
    private final TiredThread[] workers;

    private final List<TiredThread> idle;

    private int pending;

    private volatile boolean isShutdown = false;

    private volatile Throwable batchError = null;

    public TiredExecutor(int numThreads) {
        if (numThreads <= 0) {
            throw new IllegalArgumentException("Number of threads must be positive");
        }
        workers = new TiredThread[numThreads];
        idle = new java.util.ArrayList<TiredThread>(numThreads);
        for (int i = 0; i < numThreads; i++) {
            workers[i] = new TiredThread(i, 0.5 + Math.random(), this);
            idle.add(workers[i]);
            workers[i].start();
        }
        pending = 0;
    }

    public void submitAll(List<Runnable> tasks) throws InterruptedException {
        synchronized (this) {
            batchError = null;
        }

        for (Runnable task : tasks) {
            TiredThread freshestWorker = null;

            synchronized (this) {
                while (idle.isEmpty() && batchError == null) {
                    wait();
                }
                if (batchError != null) {
                    break;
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
            
            if (batchError != null) {
                if (batchError instanceof ArithmeticException) {
                    throw (ArithmeticException) batchError;
                }
                if (batchError instanceof RuntimeException) {
                    throw (RuntimeException) batchError;
                }
                throw new RuntimeException(batchError);
            }
        }
    }

    synchronized void taskCompleted(TiredThread worker, Throwable taskFailure) {
        if (taskFailure != null && batchError == null) {
            batchError = taskFailure;
            // System.err.println("Task failed with exception: " + taskFailure);
            // taskFailure.printStackTrace();
        }
        if (worker != null && !idle.contains(worker)) {
            idle.add(worker);
        }
        if (pending > 0) {
            pending--;
        }
        notifyAll();
    }

    // Shutdown. When all computation is complete, including after an error, the
    // executor shuts down
    // by sending a designated “poison pill” through each worker’s handoff queue.
    // shutdown() must wait
    // until all workers have terminated, and calling it more than once must have no
    // further effect.
    public void shutdown() throws InterruptedException {
        synchronized (this) {
            if (isShutdown) {
                return;
            }
            isShutdown = true;
        }

        for (TiredThread worker : workers) {
            worker.shutdown();

        }

    }

    public TiredThread[] getWorkers() {
        return workers.clone();
    }
}
