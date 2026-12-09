"""Run the exact paired Exp47 evaluator on the sealed UltraMS protocol."""

from score import OUT, inputs_hashes
import evaluate


if __name__ == '__main__':
    evaluate.OUT = OUT
    evaluate.registered_inputs = inputs_hashes
    evaluate.run()
