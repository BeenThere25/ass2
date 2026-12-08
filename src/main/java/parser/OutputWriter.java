package parser;

import memory.SharedMatrix;

import java.util.List;

public final class OutputWriter {
    private OutputWriter() {
    }

    public static String inference(SharedMatrix output, int[] argmax) {
        StringBuilder sb = new StringBuilder("{\"output\": ");
        appendMatrix(sb, output, 0, output.length());
        sb.append(", \"argmax\": [");
        for (int i = 0; i < argmax.length; i++) {
            if (i > 0) {
                sb.append(", ");
            }
            sb.append(argmax[i]);
        }
        return sb.append("]}").toString();
    }

    public static String training(List<SharedMatrix> epochLosses, List<SharedMatrix> weights,
                                  List<SharedMatrix> biases) {
        StringBuilder sb = new StringBuilder("{\"loss\": [");
        for (int e = 0; e < epochLosses.size(); e++) {
            if (e > 0) {
                sb.append(", ");
            }
            sb.append(NumberFormatter.format(epochLosses.get(e).get(0).toArray()[0]));
        }
        sb.append("], \"layers\": [");
        for (int l = 0; l < weights.size(); l++) {
            if (l > 0) {
                sb.append(", ");
            }
            sb.append("{\"weights\": ");
            appendMatrix(sb, weights.get(l), 0, weights.get(l).length());
            sb.append(", \"bias\": ");
            appendMatrix(sb, biases.get(l), 0, biases.get(l).length());
            sb.append('}');
        }
        return sb.append("]}").toString();
    }

    public static String error(SynapseException e) {
        return "{\"error\": {\"code\": " + quote(e.getCode())
                + ", \"at\": " + quote(e.getAt())
                + ", \"message\": " + quote(e.getMessage()) + "}}";
    }

    private static void appendMatrix(StringBuilder sb, SharedMatrix m, int from, int to) {
        sb.append('[');
        for (int i = from; i < to; i++) {
            if (i > from) {
                sb.append(", ");
            }
            double[] row = m.get(i).toArray();
            sb.append('[');
            for (int j = 0; j < row.length; j++) {
                if (j > 0) {
                    sb.append(", ");
                }
                sb.append(NumberFormatter.format(row[j]));
            }
            sb.append(']');
        }
        sb.append(']');
    }

    static String quote(String s) {
        StringBuilder sb = new StringBuilder("\"");
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"':
                    sb.append("\\\"");
                    break;
                case '\\':
                    sb.append("\\\\");
                    break;
                case '\n':
                    sb.append("\\n");
                    break;
                case '\r':
                    sb.append("\\r");
                    break;
                case '\t':
                    sb.append("\\t");
                    break;
                case '\b':
                    sb.append("\\b");
                    break;
                case '\f':
                    sb.append("\\f");
                    break;
                default:
                    if (c < 0x20) {
                        sb.append(String.format("\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
                    break;
            }
        }
        return sb.append('"').toString();
    }
}
