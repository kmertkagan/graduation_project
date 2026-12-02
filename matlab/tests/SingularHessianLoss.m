classdef SingularHessianLoss < domain.LossFunction
    %SINGULARHESSIANLOSS Linear toy loss with a zero Hessian.
    %
    %   The loss is f(x, y) = x, so its gradient is constant and its Hessian
    %   is the zero matrix. Newton-Raphson cannot take a step and must report
    %   a controlled FAILED result instead of raising an unhandled error.

    properties (SetAccess = protected)
        Name = "Singular Hessian Test Loss"
        Dimension = 2
    end

    methods
        function value = evaluate(obj, parameters)
            vector = obj.validateParameters(parameters);
            value = vector(1);
        end

        function vector = gradient(obj, parameters)
            obj.validateParameters(parameters);
            vector = [1.0; 0.0];
        end

        function matrix = hessian(obj, parameters)
            obj.validateParameters(parameters);
            matrix = zeros(2, 2);
        end
    end
end
