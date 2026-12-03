from configuracion import TOTAL_ENVIOS, EJECUTAR_CNN
from generacion_datos import generar_datos
from random_forest import entrenar_random_forest
from kmeans import entrenar_kmeans
from verificacion import verificar

def main():
    datos = generar_datos(TOTAL_ENVIOS)
    variables = entrenar_random_forest(datos)
    datos = entrenar_kmeans(datos, variables)
    if EJECUTAR_CNN:
        from cnn import entrenar_cnn
        entrenar_cnn()
    verificar(datos, TOTAL_ENVIOS)

if __name__ == "__main__":
    main()
