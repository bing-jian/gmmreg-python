#include <Python.h>

/*
References:
[0] https://docs.python.org/3/howto/cporting.html
[1]  Writing a C extension to NumPy
  http://folk.uio.no/inf3330/scripting/doc/python/NumPy/Numeric/numpy-13.html
[2]  How to extend NumPy
  https://docs.scipy.org/doc/numpy/user/c-info.how-to-extend.html
*/

#if PY_MAJOR_VERSION >= 3
#define IS_PY3K
#endif

#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include "numpy/arrayobject.h"

#include "cvgmi_API.h"

/* Number of columns of a point set; a 1-D array is a set of scalar points. */
static npy_intp num_cols(PyArrayObject *array) {
  return PyArray_NDIM(array) > 1 ? PyArray_DIM(array, 1) : 1;
}

static PyObject *py_squared_distance_matrix(PyObject *self, PyObject *args) {
  npy_intp d;
  npy_intp out_dim[2];
  PyObject *A, *B, *g;
  PyArrayObject *arrayA = NULL, *arrayB = NULL, *arrayg = NULL;
  PyArrayObject *array_dist = NULL;

  if (!PyArg_ParseTuple(args, "OOO", &A, &B, &g)) {
    return NULL;
  }

  /* PyArray_ContiguousFromObject() sets an exception on failure (e.g. wrong
   * number of dimensions or non-numeric input). */
  arrayA = (PyArrayObject *)PyArray_ContiguousFromObject(A, NPY_DOUBLE, 1, 2);
  if (arrayA == NULL) goto done;
  arrayB = (PyArrayObject *)PyArray_ContiguousFromObject(B, NPY_DOUBLE, 1, 2);
  if (arrayB == NULL) goto done;
  arrayg = (PyArrayObject *)PyArray_ContiguousFromObject(g, NPY_DOUBLE, 1, 2);
  if (arrayg == NULL) goto done;

  d = num_cols(arrayA);
  if (num_cols(arrayB) != d) {
    PyErr_SetString(PyExc_ValueError,
                    "both point sets must have the same dimension");
    goto done;
  }
  if (PyArray_SIZE(arrayg) != d * d) {
    PyErr_SetString(PyExc_ValueError,
                    "metric must be a d-by-d matrix, where d is the dimension "
                    "of the point sets");
    goto done;
  }

  out_dim[0] = PyArray_DIM(arrayA, 0);
  out_dim[1] = PyArray_DIM(arrayB, 0);
  /* squared_distance_matrix() accumulates into its output, so it must start
   * zeroed. */
  array_dist = (PyArrayObject *)PyArray_ZEROS(2, out_dim, NPY_DOUBLE, 0);
  if (array_dist == NULL) goto done;
  squared_distance_matrix((double *)PyArray_DATA(arrayA),
                          (double *)PyArray_DATA(arrayB),
                          (double *)PyArray_DATA(arrayg), (int)out_dim[0],
                          (int)out_dim[1], (int)d,
                          (double *)PyArray_DATA(array_dist));

done:
  Py_XDECREF(arrayA);
  Py_XDECREF(arrayB);
  Py_XDECREF(arrayg);
  return (PyObject *)array_dist;
}

static PyObject *py_gauss_transform(PyObject *self, PyObject *args) {
  npy_intp dim;
  double scale, value;
  PyObject *A, *B;
  PyArrayObject *arrayA = NULL, *arrayB = NULL;
  PyArrayObject *arrayGrad;
  PyObject *result = NULL;

  if (!PyArg_ParseTuple(args, "OOd", &A, &B, &scale)) {
    return NULL;
  }

  /* PyArray_ContiguousFromObject() sets an exception on failure. */
  arrayA = (PyArrayObject *)PyArray_ContiguousFromObject(A, NPY_DOUBLE, 1, 2);
  if (arrayA == NULL) goto done;
  arrayB = (PyArrayObject *)PyArray_ContiguousFromObject(B, NPY_DOUBLE, 1, 2);
  if (arrayB == NULL) goto done;

  dim = num_cols(arrayA);
  if (num_cols(arrayB) != dim) {
    PyErr_SetString(PyExc_ValueError,
                    "both point sets must have the same dimension");
    goto done;
  }

  /* The gradient has the same shape as A, including when A is 1-D. */
  arrayGrad = (PyArrayObject *)PyArray_ZEROS(
      PyArray_NDIM(arrayA), PyArray_DIMS(arrayA), NPY_DOUBLE, 0);
  if (arrayGrad == NULL) goto done;
  value = GaussTransform((double *)PyArray_DATA(arrayA),
                         (double *)PyArray_DATA(arrayB),
                         (int)PyArray_DIM(arrayA, 0),
                         (int)PyArray_DIM(arrayB, 0), (int)dim, scale,
                         (double *)PyArray_DATA(arrayGrad));
  /* "N" hands our reference to arrayGrad over to the list. */
  result = Py_BuildValue("[dN]", value, arrayGrad);

done:
  Py_XDECREF(arrayA);
  Py_XDECREF(arrayB);
  return result;
}

/*
#if PY_MAJOR_VERSION >= 3
    #define MOD_INIT(name) PyMODINIT_FUNC PyInit_##name(void)
#else
    #define MOD_INIT(name) PyMODINIT_FUNC init##name(void)
#endif

MODINIT(_extension)
*/

static PyMethodDef pyMethods[] = {
    {"squared_distance_matrix", py_squared_distance_matrix, METH_VARARGS,
     "Compute the squared distance matrix."},
    {"gauss_transform", py_gauss_transform, METH_VARARGS,
     "Compute the Gauss Transform."},
    {NULL, NULL, 0, NULL} /* Sentinel */
};

#if PY_MAJOR_VERSION >= 3
static struct PyModuleDef gmmreg_module = {
    PyModuleDef_HEAD_INIT, "_extension",
    "robust point set registration algorithm.",
    -1,  // global state
    pyMethods};

PyMODINIT_FUNC PyInit__extension(void) {
  PyObject *m;
  m = PyModule_Create(&gmmreg_module);
  if (!m) {
    return NULL;
  }
  import_array();
  return m;
}
#else

PyMODINIT_FUNC init_extension(void) {
  (void)Py_InitModule("_extension", pyMethods);
  import_array();
}

#endif
