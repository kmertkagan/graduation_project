classdef (Abstract) LossFunction < handle
    %LOSSFUNCTION Port for a scalar, twice-differentiable loss function.
    %
    %   This class belongs to the domain layer and deliberately knows nothing
    %   about optimizers, benchmarking or presentation concerns. Every
    %   optimization algorithm consumes this abstraction, so the concrete
    %   landscapes (QuadraticLoss, RosenbrockLoss) are interchangeable
    %   (dependency inversion principle).
    %
    %   Implementations expose the three mathematical primitives required by
    %   the optimization use cases:
    %
    %       evaluate(parameters) -> f(x)
    %       gradient(parameters) -> grad f(x)
    %       hessian(parameters)  -> grad^2 f(x)
    %
    %   The parameter vector is always a finite, real column vector with
    %   Dimension elements. Inputs are validated at the domain boundary so
    %   that shape or NaN problems surface before an optimizer iterates.
    %
    %   See also domain.QuadraticLoss, domain.RosenbrockLoss.

    properties (Abstract, SetAccess = protected)
        Name        % English identifier used in logs and tests
        Dimension   % Number of parameters accepted by the function (n)
    end

    properties (SetAccess = protected)
        IsConvex = false            % Whether the function is globally convex
        KnownMinimizer = []         % Analytical global minimizer, if known
        KnownMinimumValue = []      % Loss value at KnownMinimizer, if known
    end

    methods (Abstract)
        %EVALUATE Return the loss value f(x) for PARAMETERS.
        value = evaluate(obj, parameters)

        %GRADIENT Return the gradient vector grad f(x).
        vector = gradient(obj, parameters)

        %HESSIAN Return the Hessian matrix grad^2 f(x).
        matrix = hessian(obj, parameters)
    end

    methods
        function vector = validateParameters(obj, parameters)
            %VALIDATEPARAMETERS Convert PARAMETERS to a finite column vector.
            %
            %   VECTOR = VALIDATEPARAMETERS(PARAMETERS) checks that the input
            %   is a real vector with exactly Dimension elements and that it
            %   contains no NaN or infinite values. The validated vector is
            %   returned as a Dimension-by-1 column vector.
            %
            %   Both row and column inputs are accepted because MATLAB stores
            %   every vector as a two-dimensional array. The returned value is
            %   always a column vector, which is the convention used by all
            %   optimizers in this project.
            %
            %   Raises an error when the input is not numeric, is complex, has
            %   the wrong number of elements, or contains non-finite values.

            if ~isnumeric(parameters) && ~islogical(parameters)
                error("LossFunction:InvalidType", ...
                    "%s expects numeric parameters, received %s.", ...
                    obj.Name, class(parameters));
            end

            vector = double(parameters);

            if ~isvector(vector) || numel(vector) ~= obj.Dimension
                error("LossFunction:InvalidShape", ...
                    "%s expects a parameter vector with %d elements, received size %s.", ...
                    obj.Name, obj.Dimension, mat2str(size(vector)));
            end

            vector = vector(:);

            if ~isreal(vector)
                error("LossFunction:ComplexParameters", ...
                    "%s expects real parameters.", obj.Name);
            end

            if any(~isfinite(vector))
                error("LossFunction:NonFiniteParameters", ...
                    "%s received non-finite parameters: %s.", ...
                    obj.Name, mat2str(vector.', 6));
            end
        end
    end
end
