classdef OptimizationResult
    %OPTIMIZATIONRESULT Immutable snapshot of a single optimizer run.
    %
    %   Instances are value objects with read-only properties. Presentation
    %   adapters consume them, but the class never imports plotting or console
    %   formatting code.
    %
    %   Trajectory stores one parameter vector per column, so it has
    %   Dimension rows and (Iterations + 1) columns. LossHistory is a column
    %   vector with exactly one value per trajectory column, aligned with the
    %   same order.
    %
    %   The constructor accepts a single scalar struct so that the base
    %   optimizer can build the record without relying on version-specific
    %   name-value syntax. Every required field is checked explicitly.
    %
    %   Example
    %   -------
    %       options = struct( ...
    %           'Algorithm', "Gradient Descent", ...
    %           'LossFunction', "Quadratic Loss", ...
    %           'InitialParameters', [-1.5; 1.5], ...
    %           'FinalParameters', [1; 1], ...
    %           'InitialLoss', 8.375, ...
    %           'FinalLoss', 0.0, ...
    %           'BestLoss', 0.0, ...
    %           'BestParameters', [1; 1], ...
    %           'Iterations', 130, ...
    %           'GradientNorm', 1e-9, ...
    %           'ElapsedSeconds', 0.004, ...
    %           'CpuSeconds', 0.0, ...
    %           'Status', "CONVERGED", ...
    %           'StopReason', "gradient norm 1.0e-09 <= tolerance 1.0e-08", ...
    %           'Trajectory', [-1.5 1; 1.5 1], ...
    %           'LossHistory', [8.375; 0]);
    %       result = use_cases.OptimizationResult(options);
    %
    %   See also use_cases.BaseOptimizer, use_cases.BenchmarkResult.

    properties (Constant)
        CONVERGED = "CONVERGED"              % Gradient norm reached the tolerance
        MAX_ITERATIONS = "MAX_ITERATIONS"    % Iteration budget exhausted
        DIVERGED = "DIVERGED"                % Numerically invalid state detected
        FAILED = "FAILED"                    % Optimizer raised an OptimizationError
    end

    properties (SetAccess = private)
        Algorithm            % English name of the optimizer
        LossFunction         % English name of the optimized loss function
        InitialParameters    % Starting point supplied by the caller
        FinalParameters      % Last valid parameter vector reached
        InitialLoss          % Loss value at InitialParameters
        FinalLoss            % Loss value at FinalParameters
        BestLoss             % Smallest loss observed along the trajectory
        BestParameters       % Parameters at which BestLoss was observed
        Iterations           % Number of completed parameter updates
        GradientNorm         % Euclidean gradient norm at the last valid point
        ElapsedSeconds       % Wall-clock duration of the run in seconds
        CpuSeconds           % Process CPU time consumed by the run in seconds
        Status               % Why the optimization loop terminated
        StopReason           % English diagnostic message describing termination
        Trajectory           % Dimension-by-(Iterations+1) visited parameter vectors
        LossHistory          % (Iterations+1)-by-1 loss values aligned with Trajectory
    end

    properties (Dependent)
        Converged            % Whether the run met the gradient-norm tolerance
    end

    methods
        function obj = OptimizationResult(options)
            %OPTIMIZATIONRESULT Build an immutable optimization result.
            %
            %   OPTIONS must be a scalar struct with the fields Algorithm,
            %   LossFunction, InitialParameters, FinalParameters, InitialLoss,
            %   FinalLoss, BestLoss, BestParameters, Iterations, GradientNorm,
            %   ElapsedSeconds, CpuSeconds, Status, StopReason, Trajectory and
            %   LossHistory.

            if ~isstruct(options) || ~isscalar(options)
                error("OptimizationResult:InvalidOptions", ...
                    "options must be a scalar struct.");
            end

            requiredFields = { ...
                'Algorithm', 'LossFunction', 'InitialParameters', ...
                'FinalParameters', 'InitialLoss', 'FinalLoss', 'BestLoss', ...
                'BestParameters', 'Iterations', 'GradientNorm', ...
                'ElapsedSeconds', 'CpuSeconds', 'Status', 'StopReason', ...
                'Trajectory', 'LossHistory'};

            for index = 1:numel(requiredFields)
                if ~isfield(options, requiredFields{index})
                    error("OptimizationResult:MissingField", ...
                        "options.%s is required.", requiredFields{index});
                end
            end

            algorithm = OptimizationResult.toStringScalar( ...
                options.Algorithm, 'Algorithm');
            lossName = OptimizationResult.toStringScalar( ...
                options.LossFunction, 'LossFunction');
            status = OptimizationResult.toStringScalar( ...
                options.Status, 'Status');
            stopReason = OptimizationResult.toStringScalar( ...
                options.StopReason, 'StopReason');

            validStatuses = ["CONVERGED", "MAX_ITERATIONS", "DIVERGED", "FAILED"];
            if ~ismember(status, validStatuses)
                error("OptimizationResult:InvalidStatus", ...
                    "Unknown status: %s.", status);
            end

            trajectory = OptimizationResult.toDoubleArray( ...
                options.Trajectory, 'Trajectory');
            if isempty(trajectory) || ndims(trajectory) ~= 2
                error("OptimizationResult:InvalidTrajectory", ...
                    "Trajectory must be a non-empty two-dimensional array.");
            end

            lossHistory = OptimizationResult.toDoubleArray( ...
                options.LossHistory, 'LossHistory');
            lossHistory = lossHistory(:);
            if numel(lossHistory) ~= size(trajectory, 2)
                error("OptimizationResult:InvalidLossHistory", ...
                    "LossHistory must contain one value per trajectory point.");
            end

            dimension = size(trajectory, 1);

            initialParameters = OptimizationResult.toParameterVector( ...
                options.InitialParameters, dimension, 'InitialParameters');
            finalParameters = OptimizationResult.toParameterVector( ...
                options.FinalParameters, dimension, 'FinalParameters');
            bestParameters = OptimizationResult.toParameterVector( ...
                options.BestParameters, dimension, 'BestParameters');

            initialLoss = OptimizationResult.toScalarDouble( ...
                options.InitialLoss, 'InitialLoss');
            finalLoss = OptimizationResult.toScalarDouble( ...
                options.FinalLoss, 'FinalLoss');
            bestLoss = OptimizationResult.toScalarDouble( ...
                options.BestLoss, 'BestLoss');
            gradientNorm = OptimizationResult.toScalarDouble( ...
                options.GradientNorm, 'GradientNorm');
            elapsedSeconds = OptimizationResult.toScalarDouble( ...
                options.ElapsedSeconds, 'ElapsedSeconds');
            cpuSeconds = OptimizationResult.toScalarDouble( ...
                options.CpuSeconds, 'CpuSeconds');
            iterations = OptimizationResult.toScalarDouble( ...
                options.Iterations, 'Iterations');

            if ~isfinite(iterations) || iterations < 0 || ...
                    iterations ~= fix(iterations)
                error("OptimizationResult:InvalidIterations", ...
                    "Iterations must be a non-negative integer.");
            end

            obj.Algorithm = algorithm;
            obj.LossFunction = lossName;
            obj.InitialParameters = initialParameters;
            obj.FinalParameters = finalParameters;
            obj.InitialLoss = initialLoss;
            obj.FinalLoss = finalLoss;
            obj.BestLoss = bestLoss;
            obj.BestParameters = bestParameters;
            obj.Iterations = iterations;
            obj.GradientNorm = gradientNorm;
            obj.ElapsedSeconds = elapsedSeconds;
            obj.CpuSeconds = cpuSeconds;
            obj.Status = status;
            obj.StopReason = stopReason;
            obj.Trajectory = trajectory;
            obj.LossHistory = lossHistory;
        end

        function value = get.Converged(obj)
            %GET.CONVERGED Whether the run met the gradient-norm tolerance.
            value = obj.Status == use_cases.OptimizationResult.CONVERGED;
        end
    end

    methods (Access = private, Static)
        function value = toStringScalar(value, name)
            %TOSTRINGSCALAR Convert a char row or string scalar to a string.
            if isstring(value)
                if ~isscalar(value)
                    error("OptimizationResult:InvalidString", ...
                        "%s must be a string scalar.", name);
                end
            elseif ischar(value)
                if size(value, 1) ~= 1
                    error("OptimizationResult:InvalidString", ...
                        "%s must be a string scalar.", name);
                end
                value = string(value);
            else
                error("OptimizationResult:InvalidString", ...
                    "%s must be a string scalar.", name);
            end
        end

        function value = toDoubleArray(value, name)
            %TODOUBLEARRAY Convert a real numeric array to double.
            if ~isnumeric(value) && ~islogical(value)
                error("OptimizationResult:InvalidNumeric", ...
                    "%s must be numeric.", name);
            end
            value = double(value);
            if ~isreal(value)
                error("OptimizationResult:InvalidNumeric", ...
                    "%s must be real.", name);
            end
        end

        function value = toScalarDouble(value, name)
            %TOSCALARDOUBLE Convert a real numeric scalar to double.
            %
            %   Non-finite values are allowed: a diverged run may legitimately
            %   report an infinite initial loss or gradient norm, matching the
            %   Python reference implementation.
            value = OptimizationResult.toDoubleArray(value, name);
            if ~isscalar(value)
                error("OptimizationResult:InvalidScalar", ...
                    "%s must be a real scalar.", name);
            end
        end

        function value = toParameterVector(value, dimension, name)
            %TOPARAMETERVECTOR Convert a vector with DIMENSION elements.
            value = OptimizationResult.toDoubleArray(value, name);
            if ~isvector(value) || numel(value) ~= dimension
                error("OptimizationResult:InvalidParameters", ...
                    "%s must have %d elements.", name, dimension);
            end
            value = value(:);
        end
    end
end
