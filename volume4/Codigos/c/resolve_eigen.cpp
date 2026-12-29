#include <iostream>
#include <Eigen/Dense>

int main()
{
    Eigen::Matrix3d A;
    A << 4, 1, 0,
         1, 4, 1,
         0, 1, 4;
    Eigen::Vector3d b(5, 6, 5);
    Eigen::LLT<Eigen::Matrix3d> G(A);   // A = G G^T
    if (G.info() != Eigen::Success) return 1;
    std::cout << G.solve(b).transpose() << std::endl;
}
