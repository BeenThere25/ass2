package spl.synapse;

import parser.InputSpec;
import parser.Mode;
import parser.SynapseException;
import parser.Validator;
import parser.OutputWriter;
import parser.SchedulingLog;
import scheduling.TiredExecutor;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;

public class Main {
    static final String USAGE = "usage: java -jar synapse-1.0.jar <threads> <input> <output> <log>";

    public static void main(String[] args) {
        System.exit(run(args));
    }

    public static int run(String[] args) {
        if (args.length != 4) {
            return usage();
        }
        int numThreads;
        try {
            numThreads = Integer.parseInt(args[0]);
        } catch (NumberFormatException e) {
            return usage();
        }
        if (numThreads < 1) {
            return usage();
        }
        Path input = Paths.get(args[1]);
        Path output = Paths.get(args[2]);
        Path logFile = Paths.get(args[3]);

        TiredExecutor executor = new TiredExecutor(numThreads);
        try {
            String result;
            SchedulingLog log = new SchedulingLog(logFile);
            try {
                result = execute(input, executor, numThreads, log);
            } finally {
                executor.shutdown();
            }
            log.workers(executor.getWorkers());
            log.close();
            Files.write(output, (result + "\n").getBytes(StandardCharsets.UTF_8));
            return 0;
        } catch (Exception e) {
            e.printStackTrace();
            try {
                executor.shutdown();
            } catch (InterruptedException ignored) {
                Thread.currentThread().interrupt();
            }
            return 1;
        }
    }

    private static String execute(Path input, TiredExecutor executor, int numThreads,
                                  SchedulingLog log) throws InterruptedException {
        try {
            InputSpec spec = Validator.validate(input);
            BatchRunner runner = new BatchRunner(executor, numThreads, log);
            if (spec.getMode() == Mode.INFER) {
                return InferenceRunner.run(spec, runner);
            }
            return new Trainer(spec, runner).run();
        } catch (SynapseException e) {
            return OutputWriter.error(e);
        }
    }

    private static int usage() {
        System.err.println(USAGE);
        return 2;
    }
}
