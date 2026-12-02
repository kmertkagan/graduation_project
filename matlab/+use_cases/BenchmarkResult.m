classdef BenchmarkResult
    %BENCHMARKRESULT Results of several optimizers started from the same point.
    %
    %   Instances are value objects with read-only properties. The constructor
    %   enforces the two fairness invariants of the benchmark:
    %
    %     * every run must use the same loss function,
    %     * every run must start from exactly the same parameter vector.
    %
    %   Example
    %   -------
    %       benchmark = use_cases.BenchmarkResult(loss, [-1.5; 1.5], results);
    %       best = benchmark.BestResult;
    %
    %   See also use_cases.BenchmarkController,
    %   use_cases.OptimizationResult.

    properties (SetAccess = private)
        LossFunction        % Domain entity shared by every run
        InitialParameters   % Common starting point (column vector)
        Results             % Cell array of use_cases.OptimizationResult
    end

    properties (Dependent)
        BestResult          % Run that observed the smallest loss value
    end

    methods
        function obj = BenchmarkResult(lossFunction, initialParameters, results)
            %BENCHMARKRESULT Validate and store a benchmark run.

            if nargin < 3
                error("BenchmarkResult:MissingArguments", ...
                    "lossFunction, initialParameters and results are required.");
            end

            if ~isa(lossFunction, 'domain.LossFunction')
                error("BenchmarkResult:InvalidLossFunction", ...
                    "lossFunction must be an implementation of domain.LossFunction.");
            end

            if ~iscell(results) || isempty(results)
                error("BenchmarkResult:EmptyResults", ...
                    "results must be a non-empty cell array.");
            end

            initial = initialParameters;
            if ~isvector(initial)
                error("BenchmarkResult:InvalidInitialParameters", ...
                    "initialParameters must be a vector.");
            end
            initial = initial(:);

            for index = 1:numel(results)
                result = results{index};
                if ~isa(result, 'use_cases.OptimizationResult')
                    error("BenchmarkResult:InvalidResult", ...
                        "Every entry of results must be an OptimizationResult.");
                end
                if result.LossFunction ~= lossFunction.Name
                    error("BenchmarkResult:LossFunctionMismatch", ...
                        "All benchmark results must refer to the same loss function.");
                end
                if ~isequal(result.InitialParameters, initial)
                    error("BenchmarkResult:StartMismatch", ...
                        "All benchmark results must start from the same parameters.");
                end
            end

            obj.LossFunction = lossFunction;
            obj.InitialParameters = initial;
            obj.Results = results(:);
        end

        function result = get.BestResult(obj)
            %GET.BESTRESULT Return the run with the smallest best loss.

            bestLosses = cellfun(@(entry) entry.BestLoss, obj.Results);
            [~, index] = min(bestLosses);
            result = obj.Results{index};
        end
    end
end
