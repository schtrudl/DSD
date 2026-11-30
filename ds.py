def delta_sigma_4b_1b_1st(input_value: int, num_samples: int = 15) -> list[int]:
    """
    Implements a first-order 4-bit to 1-bit Delta-Sigma modulator.
    A[n] = A[n-1] + X[n] - 15*Y[n]

    Args:
        input_value (int): 4-bit input value (0-15)
        num_samples (int): Number of output samples to generate

    Returns:
        list[int]: 1-bit PDM output stream of length `num_samples`
    """
    MAX_VALUE = 0b1111
    assert 0 <= input_value <= MAX_VALUE, (
        f"Input value must be a 4-bit number (0-{MAX_VALUE})"
    )
    integrator = 0
    feedback = 0
    y = []
    for n in range(num_samples):
        # Difference (Delta)
        delta = input_value - feedback
        # Accumulate (Sigma)
        integrator += delta
        # Quantize
        y.append(int(integrator >= MAX_VALUE))
        # Noise feedback
        feedback = MAX_VALUE * y[-1]
    return y


def delta_sigma_4b_1b_2nd(input_value: int, num_samples: int = 15) -> list[int]:
    assert 0 <= input_value <= 15, "Input value must be a 4-bit number (0-15)"
    integrator1 = 0
    integrator2 = 0
    feedback = 0
    y = []
    for n in range(num_samples):
        # A[n] = A[n-1] + X[n] - 15*Y[n] (First-order Delta-Sigma)
        delta = input_value - feedback  # Difference (Delta)
        integrator1 += delta  # Accumulate (Sigma)
        integrator2 += integrator1
        output_bit = int(integrator2 >= 15)
        y.append(output_bit)
        feedback = 15 * output_bit
    return y


from itertools import product


def delta_sigma_4b_1b_lookahead(
    input_value: int, num_samples: int = 150, lookahead: int = 4
) -> list[int]:

    assert 0 <= input_value <= 15
    assert lookahead >= 1

    accumulator = 0
    output = []

    for n in range(num_samples):
        horizon = min(lookahead, num_samples - n)

        best_cost = float("inf")
        best_bit = 0

        # Test all possible future bit sequences
        for sequence in product((0, 1), repeat=horizon):
            state = accumulator
            cost = 0.0

            for bit in sequence:
                state += input_value - 15 * bit

                # Penalize accumulator error
                cost += state**2

            if cost < best_cost:
                best_cost = cost
                best_bit = sequence[0]

        # Apply only the first predicted bit
        accumulator += input_value - 15 * best_bit
        output.append(best_bit)

    return output


def delta_sigma_4b_1b_1st_circuit(
    input_value: int, num_samples: int = 150
) -> list[int]:
    assert 0 <= input_value <= 15, "Input value must be a 4-bit number (0-15)"

    accumulator = 0
    pdm_stream = []

    for n in range(num_samples):
        accumulator += input_value

        if accumulator >= 15:
            output_bit = 1
            accumulator -= 15
        else:
            output_bit = 0

        pdm_stream.append(output_bit)

    return pdm_stream


def delta_sigma_4b_2b_1st(input_value: int, num_samples: int = 15) -> list[int]:
    assert 0 <= input_value <= 15, "Input value must be a 4-bit number (0-15)"
    integrator = 0
    feedback = 0
    y = []
    for n in range(num_samples):
        delta = input_value - feedback  # Difference (Delta)
        integrator += delta  # Accumulate (Sigma)
        # 2-bit quantizer
        if integrator <= 2:
            output_code = 0  # 00
        elif integrator <= 7:
            output_code = 1  # 01
        elif integrator <= 12:
            output_code = 2  # 10
        else:
            output_code = 3  # 11
        feedback = output_code * 5
        y.append(output_code)
    return y


def dsd_to_pdm2(dsd_stream: list[int]) -> list[int]:
    accumulator = 0
    pdm2_stream = []

    for bit in dsd_stream:
        assert bit in (0, 1), "DSD input must contain only 0 and 1"

        # Convert DSD bit to 4-bit-scale input
        input_value = 15 * bit

        # Integrator
        accumulator += input_value

        # 2-bit quantizer
        if accumulator >= 37.5:
            output_code = 3
        elif accumulator >= 22.5:
            output_code = 2
        elif accumulator >= 7.5:
            output_code = 1
        else:
            output_code = 0

        # 2-bit DAC feedback
        accumulator -= 15 * output_code / 3

        pdm2_stream.append(output_code)

    return pdm2_stream


for input_value in range(16):
    pdm = delta_sigma_4b_1b_1st(input_value, 15)
    print(f"Input value: {input_value}")
    print(f"PDM stream: {pdm}")
    print(
        f"PDM Output density: {sum(pdm)}/{len(pdm)}={sum(pdm) / len(pdm)} ≈> {round(sum(pdm) / len(pdm) * 15)}"
    )
