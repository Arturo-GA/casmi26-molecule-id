# Cierre del monitor local de FRNet

Se detuvo el monitor local a las 16:02 de Lima del 8 de diciembre. Exp53 no tuvo un envío oficial y no quedó disparador de envío. El replay MFSA se mantiene sin versión en Kaggle tras el rechazo por cupo. [Registro de estados](cloud/status.log)

Por indicación de Arturo, se usó **Stop Session** en la ejecución en cola de `jarturo/casmi26-0-531-native-frnet-head/1`. La fila indicaba **CASMI26 0.531 + native FRNet head**, **Version #1 with GPU T4 x2** y **Queued**. Tras la acción esa misma fila indicó **Cancelled**. La verificación independiente mediante el CLI devolvió `KernelWorkerStatus.CANCEL_ACKNOWLEDGED` a las 16:06:50 Lima. El envío oficial que se veía en el panel seguía en **Scoring**.

Kaggle permite detener una ejecución concreta en **View Active Events → sesión del notebook exacto → … → Stop Session**. El personal de Kaggle también documenta **Edit → Version History → versión 1 → … → Cancel**, si el menú aparece. La edición o eliminación del notebook entero es una operación distinta. [Guía del personal de Kaggle](https://www.kaggle.com/product-feedback/224473) · [Editor del notebook privado](https://www.kaggle.com/code/jarturo/casmi26-0-531-native-frnet-head/edit)

Kaggle MCP y el SDK oficial exponen la cancelación por identificador de sesión. La versión impresa en el recibo de FRNet fue `1`, y la respuesta de estado del SDK 0.1.39 contiene solo el estado y el mensaje de fallo. La interfaz oficial identifica la ejecución por nombre y versión, de modo que se pudo actuar sin adivinar el identificador. [Documentación Kaggle MCP](https://www.kaggle.com/docs/mcp) · [Issue del CLI](https://github.com/Kaggle/kaggle-cli/issues/1172)
