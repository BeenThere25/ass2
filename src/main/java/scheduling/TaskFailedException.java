package scheduling;

public class TaskFailedException extends RuntimeException {
    public TaskFailedException(Throwable cause) {
        super("a task of the batch failed", cause);
    }
}
