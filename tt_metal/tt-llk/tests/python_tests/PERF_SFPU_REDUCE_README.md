# SFPU Reduce Performance Test

This directory contains comprehensive performance tests for SFPU (Streaming Floating Point Unit) reduce operations implemented in the Blackhole compute kernel.

## Overview

The performance test suite measures all reduce operation variants from `ckernel_sfpu_reduce.h`:

### Supported Operations

**Pool Types:**
- `SUM`: Summation reduction
- `AVG`: Average reduction (sum / count)
- `MAX`: Maximum value reduction
- `MIN`: Minimum value reduction

**Reduce Dimensions:**
- `REDUCE_COL`: Column-wise reduction (all pool types)
- `REDUCE_ROW`: Row-wise reduction (SUM and MAX only)

**Data Formats:**
- `Float32`: 32-bit floating point
- `Float16_b`: BFloat16 (16-bit)
- `Int32`: 32-bit signed integer (two's complement)
- `UInt32`: 32-bit unsigned integer
- `UInt16`: 16-bit unsigned integer

## Files

### Python Test Files
- `perf_sfpu_reduce.py` - Comprehensive performance test suite with two test functions:
  - `test_perf_sfpu_reduce_comprehensive`: Tests all combinations of formats, operations, and tile configurations
  - `test_perf_sfpu_reduce_single_tile_focused`: Focused single-tile measurements for critical operations

### C++ Source Files
- `sources/sfpu_reduce_perf.cpp` - Performance test kernel implementation

### Functional Tests (for reference)
- `test_sfpu_reduce.py` - Functional correctness tests
- `sources/sfpu_reduce_test.cpp` - Functional test kernel

## Running the Tests

### Run all SFPU reduce performance tests:
```bash
pytest tt_metal/tt-llk/tests/python_tests/perf_sfpu_reduce.py -v -m perf
```

### Run specific test function:
```bash
# Comprehensive test
pytest tt_metal/tt-llk/tests/python_tests/perf_sfpu_reduce.py::test_perf_sfpu_reduce_comprehensive -v -m perf

# Focused single-tile test
pytest tt_metal/tt-llk/tests/python_tests/perf_sfpu_reduce.py::test_perf_sfpu_reduce_single_tile_focused -v -m perf
```

### Run with specific parameters:
```bash
# Test only Float32 format
pytest tt_metal/tt-llk/tests/python_tests/perf_sfpu_reduce.py -v -m perf -k "Float32"

# Test only MAX reduction
pytest tt_metal/tt-llk/tests/python_tests/perf_sfpu_reduce.py -v -m perf -k "Max"

# Test only row reductions
pytest tt_metal/tt-llk/tests/python_tests/perf_sfpu_reduce.py -v -m perf -k "ReduceRow"
```

## Performance Metrics

The tests measure the following metrics using different `PerfRunType` modes:

### Measurement Modes

1. **MATH_ISOLATE** (Primary metric)
   - Measures only the SFPU computation cycles
   - Excludes unpack and pack operations
   - This is the core metric for kernel performance

2. **L1_TO_L1** (Full operation)
   - Measures complete operation timing
   - Includes unpack + math + pack
   - Represents real-world end-to-end performance

3. **UNPACK_ISOLATE**
   - Measures unpacking overhead
   - Useful for identifying data loading bottlenecks

4. **PACK_ISOLATE**
   - Measures packing overhead
   - Useful for identifying data writing bottlenecks

5. **L1_CONGESTION**
   - Measures L1 memory access patterns
   - Identifies memory bandwidth issues

## Test Configuration

### Tile Configurations

The comprehensive test covers multiple tile configurations:
- Single tile: 32×32
- Row reductions: 32×64, 32×128 (multiple columns)
- Column reductions: 64×32, 128×32 (multiple rows)
- Square blocks: 64×64, 128×128

### Loop Factors

Multiple loop factors (10, 50, 100, 200) are used to:
- Minimize profiler overhead
- Average out measurement noise
- Get stable performance readings

## Special Cases and Constraints

### Format-Specific Behavior

**UInt16 Output Widening:**
- UInt16 inputs with SUM/AVG operations can overflow
- Output is automatically widened to UInt32
- Example: 32+ columns of values up to 1000 sum to ~32000 (exceeds UInt16 max of 65535)

**Int32 Representation:**
- Two's complement for: SUM, column MAX/MIN
- Sign-magnitude for: row MAX, AVG
- This matches the kernel implementation requirements

### Unsupported Combinations

The following combinations are skipped as invalid:
- **UInt16 row MAX**: Kernel doesn't support this (column MAX works fine)
- **Multi-row blocks for row reduction**: Row reduce requires single row block
- **Multi-column blocks for column reduction**: Column reduce requires single column block
- **32-bit formats with DestAccumulation.No**: HW cannot unpack into SrcA/SrcB

## Performance Report

Results are automatically collected in the performance report, which includes:
- Cycles per operation
- Throughput (operations/second)
- Breakdown by operation stage (unpack/math/pack)
- Comparison across different formats and configurations

## Example Output

```
Test: test_perf_sfpu_reduce_comprehensive[Float32-Sum-ReduceColumn-...]
  L1_TO_L1:         1234 cycles
  MATH_ISOLATE:      456 cycles  (core SFPU kernel)
  UNPACK_ISOLATE:    234 cycles
  PACK_ISOLATE:      544 cycles
  L1_CONGESTION:     100 cycles
```

## Kernel Implementation Reference

The tests measure the performance of these kernel functions from `ckernel_sfpu_reduce.h`:

- `init_reduce()` - Initialize reduce operation
- `calculate_reduce()` - Main reduction calculation
  - `calculate_reduce_sum_avg()` - SUM/AVG column/row reduction
  - `calculate_reduce_max_min()` - MAX/MIN column reduction
  - `perform_reduce_row_max()` - MAX row reduction

## Comparison with Existing Tests

This test suite extends the existing reduce tests:

- **perf_reduce.py**: General FPU reduce operations
- **perf_sfpu_reduce_sdpa.py**: SDPA-specific SFPU reduce (Float16_b MAX column reduce)
- **test_sfpu_reduce.py**: Functional correctness tests

The new `perf_sfpu_reduce.py` provides:
- Complete coverage of all SFPU reduce variants
- Multiple data formats (Float32, Float16_b, Int32, UInt32, UInt16)
- Multiple tile configurations
- Both comprehensive and focused test modes

## Troubleshooting

### Test Failures

If tests fail to compile or run:
1. Ensure the C++ source file exists: `sources/sfpu_reduce_perf.cpp`
2. Check that the kernel header is available: `llk_sfpu/ckernel_sfpu_reduce.h`
3. Verify Python dependencies are installed
4. Check that the device is properly configured

### Performance Anomalies

If performance results seem unexpected:
- Check L1_CONGESTION values for memory bottlenecks
- Compare MATH_ISOLATE vs L1_TO_L1 to identify if overhead is from memory ops
- Increase loop_factor for more stable measurements
- Compare against baseline tests (e.g., single-tile focused test)

## Contributing

When adding new reduce operations to the kernel:
1. Add the operation to `ckernel_sfpu_reduce.h`
2. Update `test_sfpu_reduce.py` with functional tests
3. Add performance tests to `perf_sfpu_reduce.py`
4. Update this README with any new constraints or special cases

## References

- Kernel implementation: `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_reduce.h`
- Functional tests: `tt_metal/tt-llk/tests/python_tests/test_sfpu_reduce.py`
- Test C++ source: `tt_metal/tt-llk/tests/sources/sfpu_reduce_test.cpp`
