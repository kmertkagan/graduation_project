classdef OptimizationError < MException
    %OPTIMIZATIONERROR Raised when an optimizer cannot compute a valid update.
    %
    %   The base optimizer catches this specific exception and converts it
    %   into a FAILED OptimizationResult instead of letting the whole
    %   benchmark crash. Any other error is rethrown unchanged.
    %
    %   Example
    %   -------
    %       throw(use_cases.OptimizationError("Hessian matrix is singular."));
    %
    %   See also use_cases.BaseOptimizer, use_cases.OptimizationResult.

    methods
        function obj = OptimizationError(message)
            %OPTIMIZATIONERROR Create an optimization failure with MESSAGE.

            obj@MException("OptimizationError:Failed", message);
        end
    end
end
