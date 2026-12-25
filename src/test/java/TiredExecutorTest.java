import static org.junit.jupiter.api.Assertions.assertAll;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTimeoutPreemptively;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.time.Duration;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import scheduling.TiredExecutor;

public class TiredExecutorTest {

    @ParameterizedTest
    @ValueSource(ints = { 0, -1, -5 })
    void testConstructorNonPositiveThreadsThrowsIllegalArgument(int numThreads) {
        assertThrows(IllegalArgumentException.class, () -> new TiredExecutor(numThreads));
    }

    @Test
    void testSubmitAllExecutesEveryTaskBeforeReturning() {
        assertTimeoutPreemptively(Duration.ofSeconds(5), () -> {
            TiredExecutor executor = new TiredExecutor(3);
            try {
                int taskCount = 10;
                AtomicInteger completedCount = new AtomicInteger(0);
                List<Runnable> tasks = new ArrayList<>();
                for (int i = 0; i < taskCount; i++) {
                    tasks.add(completedCount::incrementAndGet);
                }

                executor.submitAll(tasks);

                assertEquals(taskCount, completedCount.get());
            } finally {
                executor.shutdown();
            }
        });
    }

    @Test
    void testSubmitAllEmptyListCompletesImmediately() {
        assertTimeoutPreemptively(Duration.ofSeconds(2), () -> {
            TiredExecutor executor = new TiredExecutor(2);
            try {
                executor.submitAll(Collections.emptyList());
                assertTrue(true);
            } finally {
                executor.shutdown();
            }
        });
    }

    @Test
    void testShutdownTerminatesWorkersAndIsIdempotent() {
        assertTimeoutPreemptively(Duration.ofSeconds(5), () -> {
            TiredExecutor executor = new TiredExecutor(3);

            executor.shutdown();
            // Calling shutdown a second time must have no further effect or error
            executor.shutdown();

            assertAll("All worker threads terminated after shutdown",
                    () -> assertEquals(3, executor.getWorkers().length),
                    () -> {
                        for (scheduling.TiredThread worker : executor.getWorkers()) {
                            assertEquals(Thread.State.TERMINATED, worker.getState());
                        }
                    });
        });
    }

  @Test
    void testSubmitAllAfterErrorStillAllowsShutdown() {
        assertTimeoutPreemptively(Duration.ofSeconds(5), () -> {
            TiredExecutor executor = new TiredExecutor(2);
            try {
                AtomicInteger runs = new AtomicInteger(0);
                List<Runnable> tasks = new ArrayList<>();
                tasks.add(() -> {
                    runs.incrementAndGet();
                    throw new ArithmeticException("simulated arithmetic failure");
                });
                for (int i = 1; i < 10; i++) {
                    tasks.add(runs::incrementAndGet);
                }

                assertThrows(ArithmeticException.class, () -> executor.submitAll(tasks));
                assertTrue(runs.get() >= 1);
                assertTrue(runs.get() < tasks.size());
            } finally {
                executor.shutdown();
            }
        });
    }
}