#pragma once
#include <array>

// Degree-seven minimax fits and degree-five endpoint stage.
inline constexpr std::array<std::array<double, 4>, 5> kMinimaxStages{{
    {{5.850014201644, -33.793220790755, 62.177186293749, -34.175513349625}},
    {{5.458081930850, -27.858572891361, 49.296288721634, -26.582217703552}},
    {{3.796769115223, -10.296335023755, 13.726569664230, -6.314163541115}},
    {{2.289785561355, -2.506330862300, 1.643733426061, -0.427192843483}},
    {{1.875, -1.25, .375, 0.}}
}};
inline constexpr double kMinimaxScale = 1.000001;
