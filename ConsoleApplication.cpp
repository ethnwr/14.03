#include <iostream>
#include <vector>
#include <random>
#include <stdexcept>

using namespace std;

/**
 * @brief Класс для работы с матрицами произвольного размера
 * 
 * Поддерживает основные матричные операции с проверкой размерностей.
 * Хранение данных осуществляется в одномерном векторе для эффективности.
 */
class Matrix {
private:
    vector<double> data;
    size_t rows, cols;
    
    // Получение индекса в одномерном массиве
    size_t index(size_t i, size_t j) const {
        return i * cols + j;
    }
    
public:
    // Конструкторы
    Matrix(size_t rows, size_t cols) : rows(rows), cols(cols), data(rows * cols, 0.0) {}
    Matrix(size_t size) : Matrix(size, size) {} // Квадратная матрица
    
    // Доступ к элементам
    double& operator()(size_t i, size_t j) {
        if (i >= rows || j >= cols) throw out_of_range("Индекс вне диапазона");
        return data[index(i, j)];
    }
    
    const double& operator()(size_t i, size_t j) const {
        if (i >= rows || j >= cols) throw out_of_range("Индекс вне диапазона");
        return data[index(i, j)];
    }
    
    // Заполнение одним значением
    void fill(double value) {
        fill(data.begin(), data.end(), value);
    }
    
    // Заполнение случайными числами
    void random(double min = 0.0, double max = 10.0) {
        random_device rd;
        mt19937 gen(rd());
        uniform_real_distribution<> dis(min, max);
        
        for (auto& elem : data) {
            elem = dis(gen);
        }
    }
    
    // Сложение матриц
    Matrix operator+(const Matrix& other) const {
        if (rows != other.rows || cols != other.cols) {
            throw invalid_argument("Размеры матриц не совпадают");
        }
        
        Matrix result(rows, cols);
        for (size_t i = 0; i < data.size(); ++i) {
            result.data[i] = data[i] + other.data[i];
        }
        return result;
    }
    
    // Вычитание матриц
    Matrix operator-(const Matrix& other) const {
        if (rows != other.rows || cols != other.cols) {
            throw invalid_argument("Размеры матриц не совпадают");
        }
        
        Matrix result(rows, cols);
        for (size_t i = 0; i < data.size(); ++i) {
            result.data[i] = data[i] - other.data[i];
        }
        return result;
    }
    
    // Умножение на число
    Matrix operator*(double scalar) const {
        Matrix result(rows, cols);
        for (size_t i = 0; i < data.size(); ++i) {
            result.data[i] = data[i] * scalar;
        }
        return result;
    }
    
    // Умножение матриц
    Matrix operator*(const Matrix& other) const {
        if (cols != other.rows) {
            throw invalid_argument("Невозможно умножить: cols != other.rows");
        }
        
        Matrix result(rows, other.cols);
        for (size_t i = 0; i < rows; ++i) {
            for (size_t j = 0; j < other.cols; ++j) {
                double sum = 0.0;
                for (size_t k = 0; k < cols; ++k) {
                    sum += (*this)(i, k) * other(k, j);
                }
                result(i, j) = sum;
            }
        }
        return result;
    }
    
    // Транспонирование
    Matrix transpose() const {
        Matrix result(cols, rows);
        for (size_t i = 0; i < rows; ++i) {
            for (size_t j = 0; j < cols; ++j) {
                result(j, i) = (*this)(i, j);
            }
        }
        return result;
    }
    
    // Создание диагональной матрицы
    static Matrix diagonal(const vector<double>& diag_elements) {
        size_t n = diag_elements.size();
        Matrix result(n);
        result.fill(0.0);
        
        for (size_t i = 0; i < n; ++i) {
            result(i, i) = diag_elements[i];
        }
        return result;
    }
    
    // Решение системы линейных уравнений AX = B (метод Гаусса)
    vector<double> solve(const vector<double>& b) const {
        if (rows != cols) {
            throw invalid_argument("Матрица должна быть квадратной");
        }
        if (b.size() != rows) {
            throw invalid_argument("Размер вектора B не соответствует матрице");
        }
        
        size_t n = rows;
        Matrix temp = *this;
        vector<double> x = b;
        
        // Прямой ход
        for (size_t i = 0; i < n; ++i) {
            // Поиск главного элемента
            size_t max_row = i;
            for (size_t k = i + 1; k < n; ++k) {
                if (abs(temp(k, i)) > abs(temp(max_row, i))) {
                    max_row = k;
                }
            }
            
            if (abs(temp(max_row, i)) < 1e-10) {
                throw runtime_error("Матрица вырождена");
            }
            
            // Обмен строк
            for (size_t j = 0; j < n; ++j) {
                swap(temp(i, j), temp(max_row, j));
            }
            swap(x[i], x[max_row]);
            
            // Нормализация
            double div = temp(i, i);
            for (size_t j = i; j < n; ++j) {
                temp(i, j) /= div;
            }
            x[i] /= div;
            
            // Вычитание из остальных строк
            for (size_t k = 0; k < n; ++k) {
                if (k != i) {
                    double mult = temp(k, i);
                    for (size_t j = i; j < n; ++j) {
                        temp(k, j) -= mult * temp(i, j);
                    }
                    x[k] -= mult * x[i];
                }
            }
        }
        
        return x;
    }
    
    // Вывод матрицы на экран
    void print() const {
        for (size_t i = 0; i < rows; ++i) {
            for (size_t j = 0; j < cols; ++j) {
                cout << (*this)(i, j) << "\t";
            }
            cout << endl;
        }
    }
    
    // Получение размеров
    size_t getRows() const { return rows; }
    size_t getCols() const { return cols; }
};

// Демонстрация работы класса
int main() {
    try {
        cout << "=== Демонстрация работы класса Matrix ===\n\n";
        
        // Создание и заполнение матриц
        cout << "1. Создание матрицы 2x2 и заполнение случайными числами:\n";
        Matrix A(2, 2);
        A.random(1.0, 5.0);
        A.print();
        
        cout << "\n2. Создание диагональной матрицы:\n";
        auto D = Matrix::diagonal({2.0, 3.0, 4.0});
        D.print();
        
        cout << "\n3. Создание матрицы B и заполнение единицами:\n";
        Matrix B(2, 2);
        B.fill(1.0);
        B.print();
        
        cout << "\n4. Сложение матриц A + B:\n";
        (A + B).print();
        
        cout << "\n5. Вычитание матриц A - B:\n";
        (A - B).print();
        
        cout << "\n6. Умножение матрицы на число (A * 2):\n";
        (A * 2.0).print();
        
        cout << "\n7. Транспонирование матрицы A:\n";
        A.transpose().print();
        
        cout << "\n8. Умножение матриц A * D (если размерности позволяют):\n";
        Matrix C(2, 3);
        C.random(1.0, 2.0);
        cout << "Матрица C (2x3):\n";
        C.print();
        
        cout << "\nМатрица D (3x3):\n";
        D.print();
        
        cout << "\nРезультат C * D:\n";
        (C * D).print();
        
        cout << "\n9. Решение системы линейных уравнений:\n";
        Matrix M(2, 2);
        M(0, 0) = 3; M(0, 1) = 1;
        M(1, 0) = 1; M(1, 1) = 2;
        cout << "Матрица M:\n";
        M.print();
        
        vector<double> b = {5, 5};
        cout << "Вектор b: [5, 5]\n";
        
        auto solution = M.solve(b);
        cout << "Решение: x1 = " << solution[0] 
                  << ", x2 = " << solution[1] << endl;
        cout << "Проверка: " << M(0,0)*solution[0] + M(0,1)*solution[1] << " = " << b[0] << endl;
        
        cout << "\n10. Демонстрация обработки ошибок:\n";
        Matrix E(2, 3);
        Matrix F(2, 2);
        
        try {
            (E + F).print(); // Должна выбросить исключение
        } catch (const exception& e) {
            cout << "Ошибка сложения: " << e.what() << endl;
        }
        
        try {
            (E * F).print(); // Должна выбросить исключение
        } catch (const exception& e) {
            cout << "Ошибка умножения: " << e.what() << endl;
        }
        
    } catch (const exception& e) {
        cerr << "Ошибка: " << e.what() << endl;
    }
    
    return 0;
}

/*

   ОТВЕТЫ НА ВОПРОСЫ

1. Какие бывают виды конструкторов?
   - Конструктор по умолчанию (без параметров)
   - Параметризованный конструктор (с параметрами)
   - Конструктор копирования (копирует объект)
   - Конструктор перемещения (move constructor) - C++11
   - Делегирующий конструктор (вызывает другой конструктор)
   - Конструктор со списком инициализации
   Пример в коде: Matrix(size_t rows, size_t cols) и Matrix(size_t size)

2. Правило большой пятёрки. Когда его стоит применять?
   Правило говорит: если класс явно определяет один из следующих методов,
   то скорее всего нужно определить все пять:
   - Деструктор
   - Конструктор копирования
   - Оператор присваивания копированием
   - Конструктор перемещения
   - Оператор присваивания перемещением
   Применять, когда класс управляет ресурсами (динамическая память, файлы, мьютексы).
   В данном классе не применяем, т.к. vector сам управляет памятью.

3. Как должен быть реализован оператор присваивания?
   - Проверка на самоприсваивание
   - Возврат *this по ссылке
   - Копирование всех данных
   - Идиома copy-and-swap для безопасности исключений
   Пример: Matrix& operator=(const Matrix& other) { ... return *this; }

4. Что такое оператор?
   Оператор - это специальная функция, которая определяет поведение
   символа операции (+, -, *, =, [] и т.д.) для пользовательских типов.
   Пример в коде: operator+, operator-, operator*, operator()

5. Какие бывают виды операторов?
   - Унарные (+, -, *, &, !, ~, ++, --)
   - Бинарные (+, -, *, /, %, ==, !=, <, >, <=, >=)
   - Тернарный (?:)
   - Операторы присваивания (=, +=, -=, *=, /=)
   - Операторы индексации ([])
   - Операторы вызова функции (())
   - Операторы доступа к членам (->, .)
   - Операторы приведения типов

6. Как определяется бинарный оператор внутри класса?
   Определяется как метод класса с одним параметром (второй операнд).
   Первый операнд - сам объект (this).
   Пример в коде: Matrix operator+(const Matrix& other) const

7. Как определяется бинарный оператор вне класса (дружественная функция)?
   Объявляется friend внутри класса, определяется снаружи с двумя параметрами.
   Пример: friend Matrix operator*(double scalar, const Matrix& m);

8. Когда оператор следует определять как метод, а когда как дружественную функцию?
   Как метод: когда левый операнд является объектом класса (операторы =, [], ->, ())
   Как дружественную: когда левый операнд не является объектом класса (например, 5 * matrix)
   или когда требуется симметричность (бинарные операторы с одинаковыми типами)

9. Чем отличается класс vector от класса list?
   vector:
   - Непрерывный блок памяти
   - Быстрый доступ по индексу O(1)
   - Медленная вставка/удаление в середине O(n)
   - Итераторы произвольного доступа
   
   list:
   - Двусвязный список (узлы в разных местах памяти)
   - Медленный доступ по индексу O(n)
   - Быстрая вставка/удаление в любом месте O(1)
   - Двунаправленные итераторы (без произвольного доступа)

10. Какими функциями среды программирования, облегчающими разработку, вы пользовались? 
    Что такое рефакторинг?
    
    Функции среды (IDE):
    - Подсветка синтаксиса
    - Автодополнение кода (IntelliSense)
    - Отладчик (точки останова, просмотр переменных)
    - Автоформатирование кода
    - Поиск и замена по проекту
    - Навигация по коду (переход к определению/объявлению)
    - Рефакторинг
    
    Рефакторинг - процесс изменения внутренней структуры программы без изменения
    её внешнего поведения. Цели: улучшение читаемости, уменьшение дублирования,
    упрощение поддержки. Примеры: переименование переменных, выделение метода,
    извлечение класса, перемещение членов.
*/
