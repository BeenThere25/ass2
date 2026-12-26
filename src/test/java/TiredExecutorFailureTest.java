import org.junit.jupiter.api.Test;
import scheduling.TiredExecutor;

import java.util.Arrays;
import java.util.Collections;

import static org.junit.jupiter.api.Assertions.assertThrows;

class TiredExecutorFailureTest {

    @Test
    void submitAllPropagatesArithmeticExceptionWithoutSwallowing() throws Exception {
        TiredExecutor executor = new TiredExecutor(2);
        try {
            assertThrows(ArithmeticException.class, () ->
                executor.submitAll(Arrays.asList(
                    () -> { /* ok */ },
                    () -> { throw new ArithmeticException("boom"); }
                ))
            );
        } finally {
            executor.shutdown();
        }
    }

    @Test
    void shutdownIsIdempotent() throws Exception {
        TiredExecutor executor = new TiredExecutor(2);
        executor.submitAll(Collections.singletonList(() -> {}));
        executor.shutdown();
        executor.shutdown(); // should be a no-op
    }
}
