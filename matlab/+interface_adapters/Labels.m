classdef Labels
    %LABELS Turkish presentation labels for losses, algorithms and statuses.
    %
    %   The domain and use-case layers only speak English identifiers so that
    %   they stay independent of the presentation language. This adapter maps
    %   those identifiers to the Turkish text shown in the console and on the
    %   figures. Unknown identifiers fall back to the original value, which
    %   keeps the adapter robust when a new algorithm or landscape is added
    %   before its translation.
    %
    %   Example
    %   -------
    %       label = interface_adapters.Labels.lossLabel("Quadratic Loss");
    %       % label = "Kuadratik Kayıp Fonksiyonu"
    %
    %   See also interface_adapters.ConsoleReporter,
    %   interface_adapters.PlotVisualizer.

    methods (Static)
        function label = lossLabel(name)
            %LOSSLABEL Return the Turkish display name of a loss function.

            switch char(string(name))
                case 'Quadratic Loss'
                    label = "Kuadratik Kayıp Fonksiyonu";
                case 'Rosenbrock Loss'
                    label = "Rosenbrock Kayıp Fonksiyonu";
                otherwise
                    label = string(name);
            end
        end

        function label = algorithmLabel(name)
            %ALGORITHMLABEL Return the display name of an optimizer.

            switch char(string(name))
                case 'Gradient Descent'
                    label = "Gradient Descent (GD)";
                case 'Adam'
                    label = "Adam";
                case 'Newton-Raphson'
                    label = "Newton-Raphson";
                otherwise
                    label = string(name);
            end
        end

        function label = statusLabel(status)
            %STATUSLABEL Return the Turkish explanation of a run status.

            switch char(string(status))
                case 'CONVERGED'
                    label = "Yakınsadı";
                case 'MAX_ITERATIONS'
                    label = "Maks. İterasyon";
                case 'DIVERGED'
                    label = "Iraksadı";
                case 'FAILED'
                    label = "Başarısız";
                otherwise
                    label = string(status);
            end
        end
    end
end
