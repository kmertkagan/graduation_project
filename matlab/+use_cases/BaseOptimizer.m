classdef (Abstract) BaseOptimizer < handle
    %BASEOPTIMIZER Template-method base class for iterative optimizers.
    %
    %   Concrete optimizers implement computeUpdate and may reset internal
    %   state in onOptimizationStart. The public optimize method is
    %   responsible for:
    %
    %     * validating the starting point,
    %     * measuring wall-clock and CPU time,
    %     * recording parameters and loss values at every step,
    %     * detecting convergence, divergence and numerical failures,
    %     * returning a uniform use_cases.OptimizationResult.
    %
    %   See also use_cases.GradientDescent, use_cases.Adam,
    %   use_cases.NewtonRaphson, use_cases.OptimizationResult.

    properties (Abstract, SetAccess = protected)
        Name    % English name of the optimizer
    end

    properties (SetAccess = protected)
        LossFunction    % Differentiable objective to minimize
        MaxIterations   % Maximum number of parameter updates
        Tolerance       % Convergence threshold on the Euclidean gradient norm
    end

    methods
        function obj = BaseOptimizer(lossFunction, maxIterations, tolerance)
            %BASEOPTIMIZER Validate the shared optimizer configuration.

            if nargin < 2 || isempty(maxIterations)
                maxIterations = 1000;
            end
            if nargin < 3 || isempty(tolerance)
                tolerance = 1e-8;
            end

            if ~isa(lossFunction, 'domain.LossFunction')
                error("BaseOptimizer:InvalidLossFunction", ...
                    "lossFunction must be an implementation of domain.LossFunction.");
            end

            if ~isnumeric(maxIterations) || ~isscalar(maxIterations) || ...
                    ~isreal(maxIterations) || ~isfinite(maxIterations) || ...
                    maxIterations <= 0 || maxIterations ~= fix(maxIterations)
                error("BaseOptimizer:InvalidMaxIterations", ...
                    "maxIterations must be a positive integer.");
            end

            if ~isnumeric(tolerance) && ~islogical(tolerance)
                error("BaseOptimizer:InvalidTolerance", ...
                    "tolerance must be a finite, non-negative number.");
            end
            tolerance = double(tolerance);
            if ~isscalar(tolerance) || ~isreal(tolerance) || ...
                    ~isfinite(tolerance) || tolerance < 0
                error("BaseOptimizer:InvalidTolerance", ...
                    "tolerance must be a finite, non-negative number.");
            end

            obj.LossFunction = lossFunction;
            obj.MaxIterations = double(maxIterations);
            obj.Tolerance = tolerance;
        end

        function result = optimize(obj, initialParameters)
            %OPTIMIZE Run the optimizer from INITIALPARAMETERS.
            %
            %   RESULT = OPTIMIZE(INITIALPARAMETERS) executes the template
            %   method and returns a uniform, immutable record of the run,
            %   including the full parameter trajectory.

            current = obj.LossFunction.validateParameters(initialParameters);
            obj.onOptimizationStart(current);

            wallTimer = tic;
            cpuStart = cputime;

            trajectory = zeros(numel(current), obj.MaxIterations + 1);
            trajectory(:, 1) = current;
            initialLoss = obj.LossFunction.evaluate(current);
            gradientVector = obj.LossFunction.gradient(current);
            lossHistory = zeros(obj.MaxIterations + 1, 1);
            lossHistory(1) = initialLoss;
            pointCount = 1;

            gradientNorm = norm(gradientVector);
            status = "MAX_ITERATIONS";
            stopReason = "maximum number of iterations reached";
            iterations = 0;

            for iteration = 1:obj.MaxIterations
                if ~isfinite(gradientNorm)
                    status = "DIVERGED";
                    stopReason = "gradient norm became non-finite";
                    break;
                end

                if gradientNorm <= obj.Tolerance
                    status = "CONVERGED";
                    stopReason = string(sprintf( ...
                        "gradient norm %.3e <= tolerance %.3e", ...
                        gradientNorm, obj.Tolerance));
                    break;
                end

                try
                    candidate = obj.computeUpdate( ...
                        current, gradientVector, iteration);
                catch caughtError
                    if isa(caughtError, 'use_cases.OptimizationError')
                        status = "FAILED";
                        stopReason = string(caughtError.message);
                        break;
                    end
                    rethrow(caughtError);
                end

                candidate = double(candidate);

                if ~isequal(size(candidate), size(current)) || ...
                        any(~isfinite(candidate))
                    status = "DIVERGED";
                    stopReason = "update produced invalid parameters";
                    break;
                end

                candidateLoss = obj.LossFunction.evaluate(candidate);
                candidateGradient = obj.LossFunction.gradient(candidate);

                if ~isfinite(candidateLoss)
                    status = "DIVERGED";
                    stopReason = "loss became non-finite";
                    break;
                end

                if any(~isfinite(candidateGradient))
                    status = "DIVERGED";
                    stopReason = "gradient became non-finite";
                    break;
                end

                current = candidate;
                gradientVector = candidateGradient;
                gradientNorm = norm(gradientVector);
                pointCount = pointCount + 1;
                trajectory(:, pointCount) = current;
                lossHistory(pointCount, 1) = candidateLoss;
                iterations = iteration;
            end

            elapsedSeconds = toc(wallTimer);
            cpuSeconds = cputime - cpuStart;

            % Trim the preallocated buffers down to the visited points.
            trajectory = trajectory(:, 1:pointCount);
            lossHistory = lossHistory(1:pointCount);

            [bestLoss, bestIndex] = min(lossHistory);

            result = use_cases.OptimizationResult(struct( ...
                'Algorithm', obj.Name, ...
                'LossFunction', obj.LossFunction.Name, ...
                'InitialParameters', trajectory(:, 1), ...
                'FinalParameters', current, ...
                'InitialLoss', initialLoss, ...
                'FinalLoss', lossHistory(end), ...
                'BestLoss', bestLoss, ...
                'BestParameters', trajectory(:, bestIndex), ...
                'Iterations', iterations, ...
                'GradientNorm', gradientNorm, ...
                'ElapsedSeconds', elapsedSeconds, ...
                'CpuSeconds', cpuSeconds, ...
                'Status', status, ...
                'StopReason', stopReason, ...
                'Trajectory', trajectory, ...
                'LossHistory', lossHistory));
        end
    end

    methods (Abstract, Access = protected)
        %COMPUTEUPDATE Return the next parameter vector.
        %
        %   PARAMETERS is the current, validated parameter vector and
        %   GRADIENT is the gradient of the loss at PARAMETERS. ITERATION is
        %   the one-based index of the current update, used by schedules such
        %   as Adam's bias correction.
        candidate = computeUpdate(obj, parameters, gradient, iteration)
    end

    methods (Access = protected)
        function onOptimizationStart(~, ~)
            %ONOPTIMIZATIONSTART Reset stateful bookkeeping before a new run.
            %
            %   The default implementation does nothing; stateful optimizers
            %   such as Adam override it so that instances can be reused.
        end
    end
end
