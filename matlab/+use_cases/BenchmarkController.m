classdef BenchmarkController
    %BENCHMARKCONTROLLER Run several optimizers on one shared landscape.
    %
    %   Optimizers are supplied as factories (function handles) rather than as
    %   instances so that every benchmark run receives a fresh object. This
    %   matters for stateful methods such as Adam, whose moment estimates are
    %   reset at the start of a run.
    %
    %   Example
    %   -------
    %       loss = domain.QuadraticLoss();
    %       factories = { ...
    %           @(l) use_cases.GradientDescent(l, 0.1, 1000, 1e-8), ...
    %           @(l) use_cases.Adam(l, 0.05, 0.9, 0.999, 1e-8, 1000, 1e-8), ...
    %           @(l) use_cases.NewtonRaphson(l, 1.0, 100, 1e-8)};
    %       controller = use_cases.BenchmarkController(loss, factories);
    %       benchmark = controller.run([-1.5; 1.5]);
    %
    %   See also use_cases.BenchmarkResult, use_cases.BaseOptimizer.

    properties (SetAccess = private)
        LossFunction            % Domain entity shared by every run
        OptimizerFactories      % Row cell array of optimizer factory handles
    end

    methods
        function obj = BenchmarkController(lossFunction, optimizerFactories)
            %BENCHMARKCONTROLLER Validate the shared loss and the factories.

            if nargin < 2
                error("BenchmarkController:MissingArguments", ...
                    "A loss function and a cell array of optimizer factories are required.");
            end

            if ~isa(lossFunction, 'domain.LossFunction')
                error("BenchmarkController:InvalidLossFunction", ...
                    "lossFunction must be an implementation of domain.LossFunction.");
            end

            if ~iscell(optimizerFactories) || isempty(optimizerFactories)
                error("BenchmarkController:InvalidFactories", ...
                    "optimizerFactories must be a non-empty cell array of function handles.");
            end

            for index = 1:numel(optimizerFactories)
                if ~isa(optimizerFactories{index}, 'function_handle')
                    error("BenchmarkController:InvalidFactory", ...
                        "Every optimizer factory must be a function handle.");
                end
            end

            obj.LossFunction = lossFunction;
            obj.OptimizerFactories = optimizerFactories(:).';
        end

        function result = run(obj, initialParameters)
            %RUN Execute every optimizer from INITIALPARAMETERS.
            %
            %   RESULT = RUN(INITIALPARAMETERS) creates one fresh optimizer per
            %   factory, verifies that their names are unique, runs them all
            %   from the same validated starting point and returns an immutable
            %   use_cases.BenchmarkResult.

            start = obj.LossFunction.validateParameters(initialParameters);

            count = numel(obj.OptimizerFactories);
            optimizers = cell(1, count);
            names = strings(1, count);

            for index = 1:count
                factory = obj.OptimizerFactories{index};
                optimizer = factory(obj.LossFunction);
                if ~isa(optimizer, 'use_cases.BaseOptimizer')
                    error("BenchmarkController:InvalidOptimizer", ...
                        "Optimizer factories must return use_cases.BaseOptimizer instances.");
                end
                optimizers{index} = optimizer;
                names(index) = optimizer.Name;
            end

            if numel(unique(names)) ~= numel(names)
                error("BenchmarkController:DuplicateNames", ...
                    "Optimizer names must be unique within a benchmark.");
            end

            results = cell(1, count);
            for index = 1:count
                results{index} = optimizers{index}.optimize(start);
            end

            result = use_cases.BenchmarkResult(obj.LossFunction, start, results);
        end
    end
end
