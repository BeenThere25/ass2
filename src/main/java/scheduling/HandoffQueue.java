package scheduling;

final class HandoffQueue {
    private Runnable item;

    synchronized void put(Runnable task) throws InterruptedException {
        throw new UnsupportedOperationException("Not implemented");
    }

    synchronized Runnable take() throws InterruptedException {
        throw new UnsupportedOperationException("Not implemented");
    }
}
