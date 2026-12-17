
    import static org.junit.jupiter.api.Assertions.assertAll;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import memory.SharedMatrix;
import memory.SharedVector;

public class SharedMatrixTest {

    private SharedMatrix buildSampleMatrix() {
        SharedVector[] rows = new SharedVector[] {
                new SharedVector(new double[] { 1.0, 2.0, 3.0 }),
                new SharedVector(new double[] { 4.0, 5.0, 6.0 }),
                new SharedVector(new double[] { 7.0, 8.0, 9.0 }),
                new SharedVector(new double[] { 10.0, 11.0, 12.0 })
        };
        return new SharedMatrix(rows);
    }

    @Test
    void testViewValidSliceSharesUnderlyingVectors() {
        SharedMatrix base = buildSampleMatrix();
        SharedMatrix sliced = base.view(1, 3);

        assertAll("View slice structure and shared vector references",
                () -> assertEquals(2, sliced.length()),
                () -> assertEquals(3, sliced.cols()),
                () -> assertSame(base.get(1), sliced.get(0)),
                () -> assertSame(base.get(2), sliced.get(1))
        );
    }

    @ParameterizedTest
    @CsvSource({
            "-1, 2",
            "0, 5",
            "2, 2",
            "3, 1"
    })
    void testViewInvalidRangeThrowsIllegalArgument(int from, int to) {
        SharedMatrix base = buildSampleMatrix();
        assertThrows(IllegalArgumentException.class, () -> base.view(from, to));
    }

    @Test
    void testReadRowMajorReturnsCopyOfAllRows() {
        SharedMatrix matrix = buildSampleMatrix();
        double[][] actual = matrix.readRowMajor();

        double[][] expected = new double[][] {
                { 1.0, 2.0, 3.0 },
                { 4.0, 5.0, 6.0 },
                { 7.0, 8.0, 9.0 },
                { 10.0, 11.0, 12.0 }
        };

        assertEquals(expected.length, actual.length);
        for (int i = 0; i < expected.length; i++) {
            int rowIndex = i;
            assertAll("Row " + rowIndex,
            //dela is the tolerance for floating point comparison, assertNotSame checks that the arrays are not the same reference
                    () -> assertArrayEquals(expected[rowIndex], actual[rowIndex], 1e-9),
                    () -> assertNotSame(expected[rowIndex], actual[rowIndex])
            );
        }
    }

    @Test
    void testReadRowMajorOnViewReturnsOnlyViewedRows() {
        SharedMatrix base = buildSampleMatrix();
        SharedMatrix view = base.view(1, 3);

        double[][] actual = view.readRowMajor();
        double[][] expected = new double[][] {
                { 4.0, 5.0, 6.0 },
                { 7.0, 8.0, 9.0 }
        };

        assertEquals(expected.length, actual.length);
        assertArrayEquals(expected[0], actual[0], 1e-9);
        assertArrayEquals(expected[1], actual[1], 1e-9);
    }
}

