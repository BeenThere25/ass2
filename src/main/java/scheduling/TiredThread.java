package scheduling;

import java.util.concurrent.atomic.AtomicLong;

public class TiredThread extends Thread implements Comparable<TiredThread> {
    static final Runnable POISON_PILL = () -> {
    };

    private final int id;
    private final double fatigueFactor;
    private final TiredExecutor executor;

    private volatile boolean alive = true;

    private final HandoffQueue handoff = new HandoffQueue();

    private volatile boolean busy = false;

    private final AtomicLong timeUsed = new AtomicLong(0);
    private final AtomicLong timeIdle = new AtomicLong(0);
    private final AtomicLong idleStartTime = new AtomicLong(0);

    public TiredThread(int id, double fatigueFactor, TiredExecutor executor) {
        this.id = id;
        this.fatigueFactor = fatigueFactor;
        this.executor = executor;
        this.idleStartTime.set(System.nanoTime());
        setName("worker-" + id);
    }

    public int getWorkerId() {
        return id;
    }

    public double getFatigue() {
        return fatigueFactor * timeUsed.get();
    }

    public boolean isBusy() {
        return busy;
    }

    public long getTimeUsed() {
        return timeUsed.get();
    }

    public long getTimeIdle() {
        return timeIdle.get();
    }

    public void newTask(Runnable task) throws InterruptedException {
        if(alive == false) {
            throw new IllegalStateException("Thread is not alive");
        }
        busy = true;
        handoff.put(task);
    }

    public void shutdown() throws InterruptedException {
        if(alive == false) {
            throw new IllegalStateException("Thread is not alive");
        }
        alive = false;
        handoff.put(POISON_PILL);
        join();
    }

    @Override
    public void run() {
        while (true) {
            Runnable taskToRun;
            try {
                taskToRun = handoff.take();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                break;
            }

            if (taskToRun == POISON_PILL) {
                //alive=false;
                return;
            }

            long idleEndTime = System.nanoTime();
            timeIdle.addAndGet(idleEndTime - idleStartTime.get());

            Throwable failure = null;
            long taskStartTime = System.nanoTime();
            try {
                taskToRun.run();
            } catch (Throwable t) {
                failure = t;
            } finally {
                long taskEndTime = System.nanoTime();
                timeUsed.addAndGet(taskEndTime - taskStartTime);
                if (taskToRun instanceof TimedTask) {
                    ((TimedTask) taskToRun).recordExecution(id, taskStartTime, taskEndTime);
                }

                busy = false;
                idleStartTime.set(System.nanoTime());
            }
            executor.taskCompleted(this, failure);
        }
    }

    @Override
    public int compareTo(TiredThread o) {
        int c = Double.compare(this.getFatigue(), o.getFatigue());
        if (c != 0) {
            return c;
        }
        return Integer.compare(this.id, o.id);
    }

}
