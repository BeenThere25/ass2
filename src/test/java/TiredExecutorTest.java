

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

import scheduling.TiredExecutor;
import scheduling.TiredThread;

public class TiredExecutorTest {

    // Helper runnable that increments a shared counter when executed by a worker thread.
   
    private static final class CountingTask implements Runnable {
        private final AtomicInteger counter;

        CountingTask(AtomicInteger counter) {
            this.counter = counter;
        }

        @Override
        public void run() {
            counter.incrementAndGet();
        }
    }

   

    /**
     * Normal execution and pool-size boundary: submitAll dispatches a batch larger
     * than the worker count and blocks until every task completes before returning.
     *
     * Waiting behavior: submitAll(...) itself performs barrier waiting on the
     * executor monitor until all pending worker tasks finish before returning.
     */
    @Test
    @Timeout(5)
    void testSubmitAllExecutesEveryTaskBeforeReturning() throws InterruptedException {
        TiredExecutor executor = new TiredExecutor(3);
        try {
            int taskCount = 20;
            // AtomicInteger prevents data races when workers update completion counts.
            AtomicInteger completedCount = new AtomicInteger(0);
            List<Runnable> tasks = new ArrayList<Runnable>();
            for (int i = 0; i < taskCount; i++) {
                tasks.add(new CountingTask(completedCount));
            }

            // Blocks on the executor monitor until pending reaches 0.
            executor.submitAll(tasks);

            assertEquals(taskCount, completedCount.get(),
                    "Every submitted task must finish before submitAll returns");
        } finally {
            
            executor.shutdown();
        }
    }

    /**
     * Empty-batch boundary: submitting an empty list must return immediately
     * without waiting on workers or throwing an exception.
     *
     * submitAll(emptyList) completes immediately because there are 0 pending tasks.
     */
    @Test
    @Timeout(2)
    void testSubmitAllEmptyBatchCompletesImmediately() throws InterruptedException {
        TiredExecutor executor = new TiredExecutor(2);
        try {
            //submitAll with an empty list should return immediately without throwing exceptions
            executor.submitAll(Collections.<Runnable>emptyList());
            //chaking if the test completes without throwing exceptions or hanging
            assertTrue(true);
        } finally {
            executor.shutdown();
        }
    }

    /**
     * Repeated batch execution: verifies that submitAll can be reused across multiple
     * sequential batches on the same executor instance.
     *
     * Each submitAll call waits for its own batch to finish before the next one starts.
     */
    @Test
    @Timeout(5)
    void testSubmitAllSupportsMultipleSequentialBatches() throws InterruptedException {
        TiredExecutor executor = new TiredExecutor(2);
        try {
            AtomicInteger totalCompleted = new AtomicInteger(0);

            List<Runnable> firstBatch = new ArrayList<Runnable>();
            for (int i = 0; i < 6; i++) {
                firstBatch.add(new CountingTask(totalCompleted));
            }
            // Wait for batch 1 to complete before submitting batch 2.
            executor.submitAll(firstBatch);
            assertEquals(6, totalCompleted.get());

            List<Runnable> secondBatch = new ArrayList<Runnable>();
            for (int i = 0; i < 4; i++) {
                secondBatch.add(new CountingTask(totalCompleted));
            }
            // Wait for batch 2 to complete on the same pool.
            executor.submitAll(secondBatch);
            assertEquals(10, totalCompleted.get());
        } finally {
            executor.shutdown();
        }
    }

    /**
     * Shutdown and idempotency: shutdown() delivers poison pills, waits for all
     * workers to reach TERMINATED, and calling it again has no further effect.
     */
    @Test
    @Timeout(5)
    void testShutdownTerminatesWorkersAndIsIdempotent() throws InterruptedException {
        TiredExecutor executor = new TiredExecutor(3);

        // First shutdown sends poison pills and waits until workers terminate.
        executor.shutdown();
        
        executor.shutdown();

        TiredThread[] workers = executor.getWorkers();
        assertEquals(3, workers.length, "Worker count must match configured pool size");

        for (int i = 0; i < workers.length; i++) {
            assertEquals(Thread.State.TERMINATED, workers[i].getState(),
                    "Worker thread must be TERMINATED after shutdown");
        }
    }

    /**
     * Post-shutdown edge case: calling submitAll after shutdown() should not hang
     * and should keep all worker threads in TERMINATED state.
     */
    @Test
    @Timeout(3)
    void testSubmitAllAfterShutdownDoesNotHang() throws InterruptedException {
        TiredExecutor executor = new TiredExecutor(2);
        executor.shutdown();

      AtomicInteger executedAfterShutdown = new AtomicInteger(0);
        List<Runnable> tasks = new ArrayList<Runnable>();
        tasks.add(new CountingTask(executedAfterShutdown));

        try {
            executor.submitAll(tasks);
        } catch (IllegalStateException ignored) {
            // Rejection after shutdown is acceptable if enforced by the executor.
        }

        TiredThread[] workers = executor.getWorkers();
        for (int i = 0; i < workers.length; i++) {
            assertEquals(Thread.State.TERMINATED, workers[i].getState());
        }
    }
}