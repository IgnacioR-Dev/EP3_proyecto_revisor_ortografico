FROM nginx:1.27
COPY default.conf.template /etc/nginx/templates/default.conf.template
COPY 10-certificado.sh /docker-entrypoint.d/10-certificado.sh
# chmod aqui porque el montaje desde Windows no conserva el permiso de ejecucion; sed quita los saltos de linea de Windows
RUN sed -i 's/\r$//' /docker-entrypoint.d/10-certificado.sh && chmod +x /docker-entrypoint.d/10-certificado.sh
